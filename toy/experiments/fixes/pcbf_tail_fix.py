# pcbf_tail_fix.py
"""PCBF (kappa=1, rho=1, query="same_time") with a CORRECTED mean-bias fix,
after an initial attempt (averaging M independent target draws directly
into x_prime, FloQ-Algorithm-1-style) was caught as conceptually wrong for
a distributional method: averaging into the PRIMARY per-sample training
pair corrupts the flow-matching signal that teaches the network the return
DISTRIBUTION's shape, training it toward a near-point-mass at the mean
instead -- valid for FloQ (whose target is explicitly a scalar mean,
"distinct from distributional RL" in their own words) but not for PCBF.

  plain      baseline PCBF, unchanged, single x_prime sample/example
  mean_aux   PRIMARY distributional pair kept exactly as plain (genuine,
             unaveraged single sample -- preserves correct shape learning);
             ADDS a separate auxiliary loss term that pulls the network's
             own averaged generated mean (m_samples fresh draws through the
             ONLINE, differentiable params) toward a low-variance
             m_samples-averaged bootstrap-mean reference (target params,
             no grad) -- averaging is only used where it's legitimate
             (estimating a mean), never substituted into the per-sample
             distributional target.

Standalone reimplementation of JaxCCSWFlowRL's same_time train_step_jit
(agent/jax_agent_ccsw.py) -- not a call into the shared module's own
_make_train_step, which has neither.

Usage:
    python pcbf_tail_fix.py --gamma 0.995 --seed 0 --steps 50000 --variant plain
    python pcbf_tail_fix.py --gamma 0.995 --seed 0 --steps 50000 --variant mean_aux --m_samples 8
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, ".")
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_learned_distribution_flow
from jax_models import ode_solve

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required")

EVAL_STATE = 10
KMAX_CORRECTED = 6000


def corrected_sampler(env, gamma, n_samples, seed, start_state=EVAL_STATE):
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[start_state]
    return rng.choice(atoms, size=n_samples, p=w / w.sum())


def make_train_step(agent, variant, m_samples):
    gamma = agent.gamma
    tau_polyak = agent.tau
    model = agent.model
    ode_steps = agent.train_ode_steps
    use_mean_aux = variant == "mean_aux"
    MEAN_AUX_WEIGHT = 0.3

    @jax.jit
    def train_step_jit(state, batch, rng):
        rng, t_rng, path_rng, aux_rng, meanpred_rng = jax.random.split(rng, 5)
        B = batch["states"].shape[0]
        states = batch["states"]
        rewards = batch["rewards"].reshape(B, 1)
        next_states = batch["next_states"]
        dones = batch["dones"].reshape(B, 1)
        terminal_current = batch.get("terminal_current", jnp.zeros((B, 1))).reshape(B, 1)

        t = jax.random.uniform(t_rng, (B, 1))
        eps_path = jax.random.normal(path_rng, (B, 1))
        gamma_mask = gamma * (1.0 - dones)

        # PRIMARY distributional pair: genuine SINGLE sample, unaveraged --
        # this is what teaches the flow the correct distribution SHAPE, and
        # must not be corrupted by averaging (that would train it toward a
        # near-point-mass at the mean instead, the FloQ-only-valid mistake).
        eps_succ = eps_path  # rho=1 -> shared noise (PCBF)
        x_prime = ode_solve(model.apply, state.target_params, eps_succ,
                             s=next_states, a=None, steps=ode_steps)
        if x_prime.ndim == 1:
            x_prime = x_prime[:, None]
        x_prime = jnp.where(dones, 0.0, x_prime)

        z_t = (1.0 - t) * eps_path + t * (rewards + gamma_mask * x_prime)
        C = x_prime - eps_path
        u_samp = rewards + gamma_mask * x_prime - eps_path

        # same_time query (PCBF)
        q_x = (1.0 - t) * eps_path + t * x_prime
        q_t = t
        g = gamma_mask

        D = model.apply({"params": state.target_params}, q_x, q_t, next_states, None)
        if D.ndim == 1:
            D = D[:, None]
        D = jnp.where(dones, -eps_path, D)

        kappa = 1.0
        v_target = u_samp + kappa * g * (D - C)
        v_target = jnp.where(terminal_current, -eps_path, v_target)

        # AUXILIARY mean-correction (separate from the primary distributional
        # pair above): legitimate use of averaging, since we're explicitly
        # estimating a MEAN here, not substituting into the per-sample
        # training target. m_samples independent target-network draws give a
        # low-variance reference for E[r + gamma*x_prime]; the model's own
        # mean is estimated by averaging its own (differentiable, ONLINE
        # params) generated samples over the same states.
        if use_mean_aux:
            eps_extra = jax.random.normal(aux_rng, (m_samples, B, 1))
            ns_rep = jnp.tile(next_states[None], (m_samples, 1))
            x_all = ode_solve(model.apply, state.target_params,
                               eps_extra.reshape(m_samples * B, 1),
                               s=ns_rep.reshape(m_samples * B), a=None, steps=ode_steps)
            x_all = jax.lax.stop_gradient(x_all.reshape(m_samples, B, 1))
            x_all = jnp.where(dones[None], 0.0, x_all)
            target_mean_ref = jnp.mean(rewards[None] + gamma_mask[None] * x_all, axis=0)  # (B,1)

        def loss_fn(params):
            v_pred = model.apply({"params": params}, z_t, t, states, None)
            if v_pred.ndim == 1:
                v_pred = v_pred[:, None]
            primary = jnp.mean((v_pred - v_target) ** 2)

            aux = 0.0
            if use_mean_aux:
                eps_pred = jax.random.normal(meanpred_rng, (m_samples, B, 1))
                s_rep = jnp.tile(states[None], (m_samples, 1))
                pred_all = ode_solve(model.apply, params,
                                      eps_pred.reshape(m_samples * B, 1),
                                      s=s_rep.reshape(m_samples * B), a=None, steps=ode_steps)
                pred_mean = jnp.mean(pred_all.reshape(m_samples, B, 1), axis=0)  # (B,1)
                aux = MEAN_AUX_WEIGHT * jnp.mean((pred_mean - target_mean_ref) ** 2)
            return primary + aux

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        new_state = state.apply_gradients(grads=grads)
        new_target = jax.tree_util.tree_map(
            lambda p, tp: tau_polyak * p + (1.0 - tau_polyak) * tp,
            new_state.params, state.target_params)
        new_state = new_state.replace(target_params=new_target)
        return new_state, rng, loss

    return train_step_jit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--variant", choices=["plain", "mean_aux"], default="plain")
    p.add_argument("--m_samples", type=int, default=8)
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--out_path", type=str, default=None)
    args = p.parse_args()

    out_path = Path(args.out_path or f"results/pcbf_tail_fix_{args.variant}_20260917.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    batch_size = 512

    env = DiscreteMCEnv(n=20)
    env.reset(seed=args.seed)
    true_returns = corrected_sampler(env, args.gamma, 20000, seed=args.seed)
    true_mean = float(np.mean(true_returns))
    print(f"=== variant={args.variant} m={args.m_samples} batch_size={batch_size} "
          f"gamma={args.gamma} oracle mean={true_mean:.4f} ===", flush=True)

    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=batch_size, gamma=args.gamma, seed=args.seed,
        kappa=1.0, noise_correlation=1.0, query="same_time")
    train_step_jit = make_train_step(agent, args.variant, args.m_samples)

    ckpt_log = []
    t0 = _time.time()
    for step in range(args.steps):
        batch_np = agent._sample_batch()
        batch = {k: jnp.array(v) for k, v in batch_np.items()}
        agent.state, agent.rng, loss = train_step_jit(agent.state, batch, agent.rng)
        if args.log_every and step % args.log_every == 0:
            l = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=1000)
            bias_pct = 100 * (float(np.mean(l)) - true_mean) / true_mean
            ckpt_log.append({"step": step, "bias_pct": bias_pct, "loss": float(loss)})
            print(f"  step={step:>7} bias={bias_pct:+.2f}% loss={float(loss):.4f}", flush=True)

    learned = np.asarray(get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=4000))
    lmean, lstd = float(learned.mean()), float(learned.std())
    bias_pct = 100 * (lmean - true_mean) / true_mean
    w1 = float(wasserstein_distance(learned, true_returns))
    p95_learned = float(np.percentile(learned, 95))
    p95_true = float(np.percentile(true_returns, 95))
    print(f"[{args.variant}] mean={lmean:.4f} std={lstd:.4f} bias={bias_pct:+.2f}% w1={w1:.4f} "
          f"p95_learned={p95_learned:.1f} p95_true={p95_true:.1f} max_learned={learned.max():.1f} "
          f"max_true={true_returns.max():.1f} ({_time.time()-t0:.0f}s)", flush=True)

    with open(out_path, "w") as f:
        json.dump({"variant": args.variant, "m_samples": args.m_samples, "batch_size": batch_size,
                    "gamma": args.gamma, "true_mean": true_mean,
                    "learned_mean": lmean, "learned_std": lstd, "bias_pct": bias_pct, "w1": w1,
                    "p95_learned": p95_learned, "p95_true": p95_true,
                    "max_learned": float(learned.max()), "max_true": float(true_returns.max()),
                    "ckpt_log": ckpt_log, "learned_samples": learned.tolist()}, f)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
