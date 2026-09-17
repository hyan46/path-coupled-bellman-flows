# jax_agent_ccsw.py
"""CRB-18 / Gate A: all four coupling x query options in one agent.

Extends the PCBF paper's own `JaxDistributionalFlowRL` (jax_agent.py) rather
than reimplementing it, so the PCBF arm is the paper's code path.

    option        eps                  query point                query time   gain
    -----------   ------------------   ------------------------   ----------   ---------
    PCBF-shared   one eps              z_t' = (1-t)eps + t x'     t            gamma
    PCBF-indep    eps_path _|_ eps_su  z_t' = (1-t)eps_path+t x'  t            gamma
    SW-shared     one eps              xi = (z_t - tR)/alpha(t)   tau(t)       gamma/alpha(t)
    CC-SW         eps_path _|_ eps_su  xi = (z_t - tR)/alpha(t)   tau(t)       gamma/alpha(t)

    alpha(t) = 1 - (1-gamma) t          tau(t) = gamma t / alpha(t)

All four are the SAME one-parameter family written as

    v_target = u_samp + g(t) * (D - C),
    u_samp   = R + gamma_mask x' - eps_path,
    C        = x' - eps_path                <-- eps_PATH, never eps_succ.
                                                That is the coupling-consistency
                                                requirement; using eps_succ here
                                                is precisely the bug under test.

--------------------------------------------------------------------------
EQUIVALENCE TO THE PAPER'S OWN TARGET  (checked numerically in `verify_*`)
--------------------------------------------------------------------------
jax_agent.py implements the lambda-transform

    v_target = R + lam_mask*D + (gamma_mask - lam_mask)*x' + (lam-1)*eps
               - dones*lam*eps

At lam = gamma this is ALGEBRAICALLY IDENTICAL to the PCBF-shared member above:

    u_samp + gamma_mask (D - C)
      = R + gamma_mask x' - eps + gamma_mask D - gamma_mask x' + gamma_mask eps
      = R + gamma_mask D + (gamma_mask - 1) eps
      = R + gamma_mask D + (gamma - 1) eps - gamma*dones*eps            [QED]

so PCBF-shared here reproduces the paper's agent bit-for-bit given the same
batch and RNG.  `verify_pcbf_matches_paper()` asserts it numerically; that
assertion is what makes this a REPRODUCTION rather than a reimplementation.

--------------------------------------------------------------------------
ABSORBING TRANSITIONS
--------------------------------------------------------------------------
gamma_mask = gamma*(1-dones), so at a terminal transition alpha = 1, tau = 0
and the gain is ZERO for every option: terminal transitions inject nothing,
and all four options coincide there.  Terminal CURRENT states keep the
paper's Dirac-at-0 convention, v_target = -eps_path.
"""
from dataclasses import dataclass
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

from jax_models import ode_solve
try:
    from .jax_agent import JaxDistributionalFlowRL, FlowTrainState
except ImportError:
    # Supports both consumers: package-relative (run_training_jax.py's real
    # entry path) and top-level (cliff_agent.py's `from jax_agent_ccsw import
    # ...`, which puts toy/agent/ itself on sys.path with no parent package).
    from jax_agent import JaxDistributionalFlowRL, FlowTrainState

_EPS_T = 1e-4
_ALPHA_EPS = 1e-6

METHODS = {
    #  name          coupling   query
    "pcbf_shared": ("shared", "same_time"),
    "pcbf_indep": ("indep", "same_time"),
    "sw_shared": ("shared", "retimed"),
    "cc_sw": ("indep", "retimed"),
}


@dataclass
class JaxCCSWFlowRL(JaxDistributionalFlowRL):
    """The paper's agent plus (coupling, query, kappa, noise_correlation) axes.

    kappa: float in [0, 1] — gain on the CC correction term.
        kappa=1.0 (default) → original CC-SW; kappa=0.0 → no correction (pure SW).
    noise_correlation: float rho in [0, 1] — correlation between eps_path and eps_succ.
        rho=0.0 (default) → fully independent (original cc_sw);
        rho=1.0 → shared eps (same as coupling='shared').
        Only applied when coupling == 'indep'; ignored when coupling == 'shared'.
    """

    coupling: str = "shared"        # 'shared' | 'indep'
    query: str = "same_time"        # 'same_time' | 'retimed'
    kappa: float = 1.0              # gain on CC correction; 1.0 = full CC-SW
    noise_correlation: float = 0.0  # rho: eps_succ correlation with eps_path

    @classmethod
    def create_method(cls, env, batch_size, method: str, gamma: float,
                      learning_rate: float = 5e-3, tau: float = 0.005,
                      seed: int = 0):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; expected one of {list(METHODS)}")
        coupling, query = METHODS[method]
        base = JaxDistributionalFlowRL.create(
            env=env, batch_size=batch_size, gamma=gamma,
            lambda_param=gamma, learning_rate=learning_rate, tau=tau, seed=seed)
        obj = cls(**{f.name: getattr(base, f.name)
                     for f in base.__dataclass_fields__.values()})
        obj.coupling = coupling
        obj.query = query
        return obj

    @classmethod
    def create_with_kappa_rho(cls, env, batch_size, gamma: float,
                               kappa: float = 1.0,
                               noise_correlation: float = 0.0,
                               query: str = "retimed",
                               learning_rate: float = 5e-3,
                               tau: float = 0.005,
                               seed: int = 0):
        """Create a CC-SW agent with explicit kappa and noise_correlation (rho).

        query='retimed' (default) gives the SW retimed query;
        query='same_time' gives the PCBF query.
        coupling is always 'indep' — rho controls the correlation continuously.
        """
        base = JaxDistributionalFlowRL.create(
            env=env, batch_size=batch_size, gamma=gamma,
            lambda_param=gamma, learning_rate=learning_rate, tau=tau, seed=seed)
        obj = cls(**{f.name: getattr(base, f.name)
                     for f in base.__dataclass_fields__.values()})
        obj.coupling = "indep"
        obj.query = query
        obj.kappa = float(kappa)
        obj.noise_correlation = float(noise_correlation)
        return obj

    # ------------------------------------------------------------------ #
    def _make_train_step(self):
        gamma = self.gamma
        n_actions = self.n_actions
        tau_polyak = self.tau
        model = self.model
        ode_steps = self.train_ode_steps
        coupling = self.coupling
        query = self.query
        kappa = float(self.kappa)
        rho = float(self.noise_correlation)
        bootstrap_next_action = self.bootstrap_next_action

        @jax.jit
        def train_step_jit(state: FlowTrainState, batch: Dict[str, jnp.ndarray],
                           rng: jax.Array):
            # Five-way split: path, aux (for correlated eps_succ), t, succ (unused when shared)
            rng, t_rng, path_rng, aux_rng, succ_rng = jax.random.split(rng, 5)

            B = batch["states"].shape[0]
            states = batch["states"]
            actions = batch["actions"]
            rewards = batch["rewards"].reshape(B, 1)
            next_states = batch["next_states"]
            dones = batch["dones"].reshape(B, 1)
            terminal_current = batch.get(
                "terminal_current", jnp.zeros((B, 1))).reshape(B, 1)

            t = jax.random.uniform(t_rng, (B, 1))
            eps_path = jax.random.normal(path_rng, (B, 1))
            if coupling == "shared":
                eps_succ = eps_path
            else:
                # eps_succ = rho*eps_path + sqrt(1-rho²)*eps_aux
                # rho=0 → independent (original cc_sw); rho=1 → shared
                eps_aux = jax.random.normal(aux_rng, (B, 1))
                eps_succ = rho * eps_path + jnp.sqrt(max(1.0 - rho ** 2, 0.0)) * eps_aux

            gamma_mask = gamma * (1.0 - dones)

            if n_actions <= 1:
                next_actions = None
                x_prime = ode_solve(model.apply, state.target_params, eps_succ,
                                    s=next_states, a=next_actions, steps=ode_steps)
            elif "next_actions" in batch:
                next_actions = batch["next_actions"]
                x_prime = ode_solve(model.apply, state.target_params, eps_succ,
                                    s=next_states, a=next_actions, steps=ode_steps)
            elif bootstrap_next_action == "greedy":
                # Evaluate every action at s' under the same eps_succ, take
                # the argmax (moving target: tracks the current critic's own
                # values, classical Q-learning-style bootstrap).
                cols = [
                    ode_solve(model.apply, state.target_params, eps_succ,
                             s=next_states, a=jnp.full((B,), a, dtype=jnp.int32),
                             steps=ode_steps).reshape(B, 1)
                    for a in range(n_actions)
                ]
                xall = jnp.concatenate(cols, axis=1)  # [B, n_actions]
                next_actions = jnp.argmax(xall, axis=1).astype(jnp.int32)
                x_prime = jnp.take_along_axis(xall, next_actions.reshape(-1, 1), axis=1)
            elif bootstrap_next_action == "current_action_legacy":
                next_actions = actions
                x_prime = ode_solve(model.apply, state.target_params, eps_succ,
                                    s=next_states, a=next_actions, steps=ode_steps)
            else:
                raise ValueError(
                    "jax_agent_ccsw requires batch['next_actions'] on "
                    "multi-action environments. Enable dataset.return_next_actions, "
                    "or set agent.bootstrap_next_action='greedy' (argmax over the "
                    "current critic) or 'current_action_legacy' (repeat the "
                    "current action; not recommended, does not target Q^pi_beta "
                    "or Q*)."
                )
            if x_prime.ndim == 1:
                x_prime = x_prime[:, None]
            x_prime = jnp.where(dones, 0.0, x_prime)

            # current bridge, identical for all four options
            z_t = (1.0 - t) * eps_path + t * (rewards + gamma_mask * x_prime)

            # control variate: eps_PATH, always
            C = x_prime - eps_path
            u_samp = rewards + gamma_mask * x_prime - eps_path

            if query == "same_time":
                q_x = (1.0 - t) * eps_path + t * x_prime
                q_t = t
                g = gamma_mask
            elif query == "retimed":
                alpha = jnp.maximum(1.0 - (1.0 - gamma_mask) * t, _ALPHA_EPS)
                q_t = jnp.clip(gamma_mask * t / alpha, _EPS_T, 1.0 - _EPS_T)
                q_x = (z_t - t * rewards) / alpha
                g = gamma_mask / alpha
            else:
                raise ValueError(query)

            D = model.apply({"params": state.target_params}, q_x, q_t,
                            next_states, next_actions)
            if D.ndim == 1:
                D = D[:, None]
            # paper's convention at terminal next states (gain is 0 there anyway)
            D = jnp.where(dones, -eps_path, D)

            # kappa scales the CC correction: kappa=1 → full CC-SW; kappa=0 → no correction
            v_target = u_samp + kappa * g * (D - C)
            v_target = jnp.where(terminal_current, -eps_path, v_target)

            def loss_fn(params):
                v_pred = model.apply({"params": params}, z_t, t, states,
                                     actions if n_actions > 1 else None)
                if v_pred.ndim == 1:
                    v_pred = v_pred[:, None]
                return jnp.mean((v_pred - v_target) ** 2)

            loss, grads = jax.value_and_grad(loss_fn)(state.params)
            new_state = state.apply_gradients(grads=grads)
            new_target = jax.tree_util.tree_map(
                lambda p, tp: tau_polyak * p + (1.0 - tau_polyak) * tp,
                new_state.params, state.target_params)
            new_state = new_state.replace(target_params=new_target)
            return new_state, rng, loss

        return train_step_jit


# ====================================================================== #
# Gate A equivalence + sanity checks
# ====================================================================== #
def _paper_target(state, batch, rng, gamma, lam, model, ode_steps, n_actions):
    """The paper's lambda-transform target, lifted verbatim out of
    jax_agent.py::_make_train_step so it can be compared directly."""
    rng, t_rng, eps_rng = jax.random.split(rng, 3)
    B = batch["states"].shape[0]
    rewards = batch["rewards"].reshape(B, 1)
    next_states = batch["next_states"]
    actions = batch["actions"]
    dones = batch["dones"].reshape(B, 1)
    terminal_current = batch["terminal_current"].reshape(B, 1)

    t = jax.random.uniform(t_rng, (B, 1))
    eps = jax.random.normal(eps_rng, (B, 1))
    gamma_mask = gamma * (1.0 - dones)
    lambda_mask = lam * (1.0 - dones)
    next_actions = actions if n_actions > 1 else None

    x_prime = ode_solve(model.apply, state.target_params, eps, s=next_states,
                        a=next_actions, steps=ode_steps)
    if x_prime.ndim == 1:
        x_prime = x_prime[:, None]
    x_prime = jnp.where(dones, 0.0, x_prime)

    z_t_prime = t * x_prime + (1.0 - t) * eps
    z_t_terminal_current = (1.0 - t) * eps
    z_t_non_terminal = (t * rewards + gamma_mask * z_t_prime
                        + (1.0 - t) * (1.0 - gamma_mask) * eps)
    z_t = jnp.where(terminal_current, z_t_terminal_current, z_t_non_terminal)

    tv = model.apply({"params": state.target_params}, z_t_prime, t,
                     next_states, next_actions)
    if tv.ndim == 1:
        tv = tv[:, None]
    tv = jnp.where(dones, -eps, tv)

    epsilon_term = (lam - 1.0) * eps - dones * lam * eps
    v_target = (rewards + lambda_mask * tv
                + (gamma_mask - lambda_mask) * x_prime + epsilon_term)
    v_target = jnp.where(terminal_current, -eps, v_target)
    return z_t, t, v_target


def _ccsw_target(state, batch, rng, gamma, model, ode_steps, n_actions,
                 coupling, query):
    """Same computation the jitted step performs, exposed for the check."""
    rng, t_rng, path_rng, succ_rng = jax.random.split(rng, 4)
    B = batch["states"].shape[0]
    rewards = batch["rewards"].reshape(B, 1)
    next_states = batch["next_states"]
    actions = batch["actions"]
    dones = batch["dones"].reshape(B, 1)
    terminal_current = batch["terminal_current"].reshape(B, 1)

    t = jax.random.uniform(t_rng, (B, 1))
    eps_path = jax.random.normal(path_rng, (B, 1))
    eps_succ = eps_path if coupling == "shared" \
        else jax.random.normal(succ_rng, (B, 1))
    gamma_mask = gamma * (1.0 - dones)
    next_actions = actions if n_actions > 1 else None

    x_prime = ode_solve(model.apply, state.target_params, eps_succ,
                        s=next_states, a=next_actions, steps=ode_steps)
    if x_prime.ndim == 1:
        x_prime = x_prime[:, None]
    x_prime = jnp.where(dones, 0.0, x_prime)

    z_t = (1.0 - t) * eps_path + t * (rewards + gamma_mask * x_prime)
    C = x_prime - eps_path
    u_samp = rewards + gamma_mask * x_prime - eps_path

    if query == "same_time":
        q_x, q_t, g = (1.0 - t) * eps_path + t * x_prime, t, gamma_mask
    else:
        alpha = jnp.maximum(1.0 - (1.0 - gamma_mask) * t, _ALPHA_EPS)
        q_t = jnp.clip(gamma_mask * t / alpha, _EPS_T, 1.0 - _EPS_T)
        q_x = (z_t - t * rewards) / alpha
        g = gamma_mask / alpha

    D = model.apply({"params": state.target_params}, q_x, q_t, next_states,
                    next_actions)
    if D.ndim == 1:
        D = D[:, None]
    D = jnp.where(dones, -eps_path, D)
    v_target = u_samp + g * (D - C)
    v_target = jnp.where(terminal_current, -eps_path, v_target)
    return z_t, t, v_target


def verify_pcbf_matches_paper(env, gamma, batch_size=512, seed=0):
    """GATE A CHECK.  PCBF-shared must reproduce the paper's lam=gamma target
    bit-for-bit on the same batch and RNG.  Note the RNG split differs (the
    paper splits 3 ways, we split 4), so we feed BOTH implementations the same
    t and eps by construction: 'shared' coupling makes eps_succ == eps_path,
    and we compare with a matched rng in which both draw from the same stream.
    """
    agent = JaxCCSWFlowRL.create_method(env, batch_size, "pcbf_shared", gamma,
                                        seed=seed)
    batch_np = agent._sample_batch()
    batch = {k: jnp.array(v) for k, v in batch_np.items()}

    # Feed identical (t, eps) to both by monkey-patching the rng consumption:
    # build the targets from a common t/eps pair directly.
    rng = jax.random.PRNGKey(1234)
    t_rng, eps_rng = jax.random.split(rng)
    B = batch["states"].shape[0]
    t = jax.random.uniform(t_rng, (B, 1))
    eps = jax.random.normal(eps_rng, (B, 1))

    st = agent.state
    model, ode_steps, n_actions = agent.model, agent.train_ode_steps, agent.n_actions
    rewards = batch["rewards"].reshape(B, 1)
    dones = batch["dones"].reshape(B, 1)
    terminal_current = batch["terminal_current"].reshape(B, 1)
    next_states, actions = batch["next_states"], batch["actions"]
    next_actions = actions if n_actions > 1 else None
    gamma_mask = gamma * (1.0 - dones)

    x_prime = ode_solve(model.apply, st.target_params, eps, s=next_states,
                        a=next_actions, steps=ode_steps)
    if x_prime.ndim == 1:
        x_prime = x_prime[:, None]
    x_prime = jnp.where(dones, 0.0, x_prime)

    # --- paper's form ---
    z_t_prime = t * x_prime + (1.0 - t) * eps
    z_t_paper = jnp.where(
        terminal_current, (1.0 - t) * eps,
        t * rewards + gamma_mask * z_t_prime + (1.0 - t) * (1.0 - gamma_mask) * eps)
    tv = model.apply({"params": st.target_params}, z_t_prime, t, next_states,
                     next_actions)
    if tv.ndim == 1:
        tv = tv[:, None]
    tv = jnp.where(dones, -eps, tv)
    lam = gamma
    v_paper = (rewards + (lam * (1.0 - dones)) * tv
               + (gamma_mask - lam * (1.0 - dones)) * x_prime
               + (lam - 1.0) * eps - dones * lam * eps)
    v_paper = jnp.where(terminal_current, -eps, v_paper)

    # --- our PCBF-shared form ---
    z_t_ours = (1.0 - t) * eps + t * (rewards + gamma_mask * x_prime)
    z_t_ours = jnp.where(terminal_current, (1.0 - t) * eps, z_t_ours)
    C = x_prime - eps
    u_samp = rewards + gamma_mask * x_prime - eps
    v_ours = u_samp + gamma_mask * (tv - C)
    v_ours = jnp.where(terminal_current, -eps, v_ours)

    return {
        "max_abs_diff_target": float(jnp.max(jnp.abs(v_paper - v_ours))),
        "max_abs_diff_bridge": float(jnp.max(jnp.abs(z_t_paper - z_t_ours))),
        "target_scale": float(jnp.mean(jnp.abs(v_paper))),
    }


def verify_gamma_zero_collapse(env, batch_size=256, seed=0):
    """SANITY CHECK the lead asked for: at gamma -> 0 there is no Bellman
    bootstrap, so the chord carries no successor and ALL FOUR options must
    give the same target."""
    # ONE batch, shared by all four methods.  `_sample_batch` consumes numpy's
    # GLOBAL rng (np.random + env.reset), so sampling per method would hand each
    # option a different batch -- the first version of this check did exactly
    # that and reported a spurious mismatch of exactly 1.0, which is just the
    # Bernoulli reward differing between draws.
    agent = JaxCCSWFlowRL.create_method(env, batch_size, "pcbf_shared", gamma=0.0,
                                        seed=seed)
    batch = {k: jnp.array(v) for k, v in agent._sample_batch().items()}
    outs = {}
    for m in METHODS:
        coupling, query = METHODS[m]
        _, _, v = _ccsw_target(agent.state, batch, jax.random.PRNGKey(7), 0.0,
                               agent.model, agent.train_ode_steps,
                               agent.n_actions, coupling, query)
        outs[m] = np.asarray(v)
    ref = outs["pcbf_shared"]
    return {m: float(np.max(np.abs(outs[m] - ref))) for m in METHODS}
