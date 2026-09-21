"""Value Flows (ICLR 2026) critic loss, ported to the toy harness.

WHY THIS FILE EXISTS. Until now this project's "BCFM" arm was
create_with_kappa_rho(kappa=0, rho=1, same_time) -- a corner of OUR OWN agent -- and was labelled
in several places as "the ACTUAL BCFM from the Value Flows paper". Checking value-flows/agents/
value_flows.py showed that is only ONE of the two terms in their critic:

    critic_loss = bcfm_lambda * bcfm_loss + dcfm_lambda * dcfm_loss      # BOTH default 1.0

so the published method was never implemented here, and our kappa axis does not contain it.
This file implements both terms so the three bootstrapping styles can actually be compared.

THE TWO TERMS, transcribed from their critic_loss():

  BCFM  (their lines ~47-72) -- sample bootstrap, shared noise, direct-time query:
      next_returns = ODE(target, eps, s', a')            # FULL integration 0->1
      returns      = r + gamma*mask*next_returns
      z_t          = t*returns + (1-t)*eps               # SAME eps as the successor draw
      target       = returns - eps
      loss         = (v(z_t, t, s, a) - target)^2
    This term alone IS our (same_time, rho=1, kappa=0) arm. That much of the old claim was right.

  DCFM  (their lines ~74-103) -- VELOCITY bootstrap at a PARTIAL-INTEGRATION query:
      x'_t   = ODE(target, eps, s', a', end_times=t)     # integrate only 0->t, per sample
      z      = r + gamma*mask*x'_t
      target = v_target(x'_t, t, s', a')                 # the TARGET NETWORK'S VELOCITY
      loss   = (v(z, t, s, a) - target)^2
    The query point x'_t is neither our same_time query (x' - eps at time t) nor our retimed
    query ((z_t - tR)/alpha at time gamma*t/alpha). It is a third construction, which is why
    Value Flows sits OUTSIDE our (clock, rho, kappa) family rather than at a point in it.

FIDELITY CAVEATS -- read before citing any number from this agent:
  1. SINGLE CRITIC -- and per Hao (2026-09-21, PCBF's author) this is NOT load-bearing here.
     Value Flows uses twin flows (critic_flow1/2) with min/mean aggregation; the toy harness is
     single-network, so ret_agg / q_agg are absent. Hao's statement is about PCBF's twin-min:
     it is load-bearing only for CONTROLLED environments, not for toys. The mechanism explains
     why that transfers: twin-min (clipped-double-Q) exists to counteract MAXIMISATION bias over
     actions, and these toys are policy-evaluation MRPs with a single action (Discrete(1)), so
     there is no max and no overestimation to control.
     NOTE ON SCOPE: the author's statement covers PCBF. Extending it to Value Flows is MY
     inference from the same mechanism, not his claim. It is well-founded (same absence of a
     max) but if a Value Flows number is ever contested, this is the assumption to test first.
     The caveat DOES return at OGBench/controlled scale, where the max exists.
  2. CONFIDENCE WEIGHTS OFF BY DEFAULT. Their weights = sigmoid(-temp/ret_std) + 0.5 need a JVP
     through the ODE (jac_eps_prod). Implemented behind --confidence_weights, default OFF, so
     the default run isolates the two bootstrap terms.
  3. Offline actor / rejection-sampled next actions are irrelevant here: the toy envs are
     policy-evaluation MRPs with a single action.
Anything reported from this file must carry these caveats; it is a port of their CRITIC LOSS onto
our toy MRPs, not a reproduction of their full agent.
"""
from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np

from agent.jax_agent_ccsw import JaxCCSWFlowRL


def ode_solve_to(apply_fn, params, x0, end_t, s=None, a=None, steps: int = 20):
    """Euler-integrate the flow from 0 to a PER-SAMPLE end time.

    Mirrors value_flows.compute_flow_returns(..., end_times=times): step_size = (end-init)/n
    with init=0, and the velocity is evaluated at times = i*step_size. `end_t` is [B,1], so each
    sample integrates to its own t -- that is the whole point of the DCFM query and it cannot be
    done with the existing ode_solve(), which always integrates 0->1.
    """
    dt = end_t / steps

    def body(x, i):
        t = i * dt
        v = apply_fn({"params": params}, x, t, s, a)
        if v.ndim == 1:
            v = v[:, None]
        return x + dt * v, None

    x, _ = jax.lax.scan(body, x0, jnp.arange(steps, dtype=jnp.float32))
    return x


class JaxValueFlowsRL(JaxCCSWFlowRL):
    """Value Flows critic loss on the toy harness. Reuses the parent's env sampler, model and
    eval path unchanged, so any difference against ReBF/PCBF/BCFM is the LOSS, not the setup."""

    @classmethod
    def create_value_flows(cls, env, batch_size, gamma, seed,
                           bcfm_lambda: float = 1.0, dcfm_lambda: float = 1.0,
                           num_flow_steps: int = 20, confidence_weights: bool = False,
                           confidence_weight_temp: float = 0.3, **kw):
        # Built on the shared-noise/direct-time corner because their BCFM term uses exactly that
        # coupling; the DCFM term is added in _make_train_step below.
        obj = cls.create_with_kappa_rho(env=env, batch_size=batch_size, gamma=gamma, seed=seed,
                                        kappa=0.0, noise_correlation=1.0, query="same_time", **kw)
        obj.bcfm_lambda = float(bcfm_lambda)
        obj.dcfm_lambda = float(dcfm_lambda)
        obj.num_flow_steps = int(num_flow_steps)
        obj.confidence_weights = bool(confidence_weights)
        obj.confidence_weight_temp = float(confidence_weight_temp)
        obj._train_step_jit = None          # force rebuild with THIS class's loss
        return obj

    def _make_train_step(self):
        model = self.model
        gamma = float(self.gamma)
        ode_steps = int(getattr(self, "num_flow_steps", 20))
        bcfm_lam = float(getattr(self, "bcfm_lambda", 1.0))
        dcfm_lam = float(getattr(self, "dcfm_lambda", 1.0))
        use_cw = bool(getattr(self, "confidence_weights", False))
        cw_temp = float(getattr(self, "confidence_weight_temp", 0.3))
        n_actions = int(getattr(self, "n_actions", 1))

        @jax.jit
        def train_step_jit(state, batch: Dict[str, jnp.ndarray], rng: jax.Array):
            rng, t_rng, eps_rng = jax.random.split(rng, 3)
            B = batch["states"].shape[0]
            states = batch["states"]
            actions = batch["actions"] if n_actions > 1 else None
            rewards = batch["rewards"].reshape(B, 1)
            next_states = batch["next_states"]
            dones = batch["dones"].reshape(B, 1)
            next_actions = actions

            t = jax.random.uniform(t_rng, (B, 1))
            # ONE eps, used for both the successor draw and the path -- their footnote 4.
            eps = jax.random.normal(eps_rng, (B, 1))
            gamma_mask = gamma * (1.0 - dones)

            tp = state.target_params

            # ---- BCFM term: full integration, sample bootstrap, no velocity read ----
            x1 = ode_solve_to(model.apply, tp, eps, jnp.ones((B, 1)),
                              s=next_states, a=next_actions, steps=ode_steps)
            x1 = jnp.where(dones, 0.0, x1)
            returns = rewards + gamma_mask * x1
            z_bcfm = t * returns + (1.0 - t) * eps
            tgt_bcfm = returns - eps

            # ---- DCFM term: PARTIAL integration to t, then read the target VELOCITY ----
            x_t = ode_solve_to(model.apply, tp, eps, t,
                               s=next_states, a=next_actions, steps=ode_steps)
            x_t = jnp.where(dones, 0.0, x_t)
            z_dcfm = rewards + gamma_mask * x_t
            tgt_dcfm = model.apply({"params": tp}, x_t, t, next_states, next_actions)
            if tgt_dcfm.ndim == 1:
                tgt_dcfm = tgt_dcfm[:, None]
            # at a terminal successor the successor flow carries no information
            tgt_dcfm = jnp.where(dones, -eps, tgt_dcfm)

            if use_cw:
                _, jvp = jax.jvp(lambda z: model.apply({"params": tp}, z, jnp.ones((B, 1)),
                                                       next_states, next_actions),
                                 (x1,), (jnp.ones_like(x1),))
                ret_std = jnp.sqrt(jnp.square(jvp.reshape(B, 1)))
                w = jax.nn.sigmoid(-cw_temp / jnp.maximum(ret_std, 1e-6)) + 0.5
                w = jax.lax.stop_gradient(w)
            else:
                w = jnp.ones((B, 1))

            def loss_fn(params):
                v_b = model.apply({"params": params}, z_bcfm, t, states, actions)
                v_d = model.apply({"params": params}, z_dcfm, t, states, actions)
                if v_b.ndim == 1:
                    v_b = v_b[:, None]
                if v_d.ndim == 1:
                    v_d = v_d[:, None]
                l_b = jnp.square(v_b - jax.lax.stop_gradient(tgt_bcfm))
                l_d = jnp.square(v_d - jax.lax.stop_gradient(tgt_dcfm))
                return jnp.mean(w * (bcfm_lam * l_b + dcfm_lam * l_d))

            loss, grads = jax.value_and_grad(loss_fn)(state.params)
            state = state.apply_gradients(grads=grads)
            state = state.replace(target_params=jax.tree_util.tree_map(
                lambda p, q: self_tau * p + (1.0 - self_tau) * q, state.params, state.target_params))
            return state, rng, loss

        self_tau = float(getattr(self, "tau", 0.005))
        return train_step_jit
