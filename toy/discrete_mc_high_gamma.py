# discrete_mc_high_gamma.py
"""rho0/rho1/pcbf/BCFM comparison on discrete_mc at gamma=0.995 (mimics
OGBench's actual discount, per this project's own horizon-amplification
note: 100.3x at gamma=0.995 vs 5.3x at gamma=0.9).

IMPORTANT: discrete_mc_env.py's sample_theoretical_distribution() has a
confirmed bug at high gamma -- it calls _exact_law(gamma) with the
hardcoded default kmax=600, which silently drops ~8.4% of probability
mass at gamma=0.99/0.995 (verified via exact linear algebra on the
explicit transition matrix: mass_tracked=0.9165 at kmax=600, vs 1.0000 at
kmax=6000). This script bypasses the buggy default entirely -- both for
BCFM's training data (learned the hard way from the solitaire oracle bug:
BCFM must never train on a truncated/wrong reference) and for evaluating
all four methods.

Usage:
    python discrete_mc_high_gamma.py --seed 0 --steps 50000 --gamma 0.995
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax

sys.path.insert(0, ".")
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_models import Velocity, ode_solve
from jax_evaluation import get_learned_distribution_flow

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required")

EVAL_STATE = 10
KMAX_CORRECTED = 6000


def corrected_sampler(env, gamma, n_samples, seed, start_state=EVAL_STATE):
    """Bypasses sample_theoretical_distribution()'s buggy default kmax=600."""
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[start_state]
    tot = w.sum()
    return rng.choice(atoms, size=n_samples, p=w / tot)


def train_bootstrapped(env, gamma, seed, steps, method_kwargs, n_eval_samples=4000,
                        true_mean=None, log_every=0, log_list=None):
    np.random.seed(seed)
    env.reset(seed=seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=seed, **method_kwargs
    )
    for step in range(steps):
        agent.train_step()
        if log_every and step % log_every == 0:
            l = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=1000)
            bias_pct = 100 * (float(np.mean(l)) - true_mean) / true_mean if true_mean else None
            log_list.append({"step": step, "mean": float(np.mean(l)), "bias_pct": bias_pct})
    learned = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=n_eval_samples)
    return np.asarray(learned)


def train_bcfm(env, gamma, seed, steps, batch_size=512, n_eval_samples=4000):
    model = Velocity(n_states=1, n_actions=1, hidden=256, emb_dim=16)
    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)
    x0 = jnp.zeros((1, 1)); t0 = jnp.zeros((1, 1)); s0 = jnp.zeros((1,), dtype=jnp.int32)
    params = model.init(init_rng, x0, t0, s0)["params"]
    tx = optax.adam(5e-3)
    opt_state = tx.init(params)

    def loss_fn(params, z_t, t, s, v_target):
        v_pred = model.apply({"params": params}, z_t, t, s)
        return jnp.mean((v_pred - v_target) ** 2)
    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    for step in range(steps):
        rng, t_rng, eps_rng = jax.random.split(rng, 3)
        G = corrected_sampler(env, gamma, batch_size, seed=1_000_000 + step)  # CORRECTED oracle, not the buggy default
        G = jnp.asarray(G, dtype=jnp.float32).reshape(-1, 1)
        eps = jax.random.normal(eps_rng, (batch_size, 1))
        t = jax.random.uniform(t_rng, (batch_size, 1))
        z_t = t * G + (1 - t) * eps
        v_target = G - eps
        s = jnp.zeros((batch_size,), dtype=jnp.int32)
        loss, grads = grad_fn(params, z_t, t, s, v_target)
        updates, opt_state = tx.update(grads, opt_state)
        params = optax.apply_updates(params, updates)

    eps_eval = jax.random.normal(jax.random.PRNGKey(seed + 9999), (n_eval_samples, 1))
    s_eval = jnp.zeros((n_eval_samples,), dtype=jnp.int32)
    learned = ode_solve(model.apply, params, eps_eval, s=s_eval, a=None, steps=50)
    return np.asarray(learned).flatten()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--methods", nargs="+", default=["rho0", "rho1", "pcbf", "bcfm"])
    p.add_argument("--log_every", type=int, default=0, help="D0: log bias-vs-steps checkpoints for bootstrapped methods (0=disabled)")
    p.add_argument("--out_path", type=str, default="results/discrete_mc_high_gamma_20260916.json")
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = DiscreteMCEnv(n=20)
    true_returns = corrected_sampler(env, args.gamma, 20000, seed=args.seed)
    true_mean = float(np.mean(true_returns))
    true_std = float(np.std(true_returns))
    print(f"CORRECTED oracle mean (state={EVAL_STATE}, gamma={args.gamma}): {true_mean:.4f} (std={true_std:.4f})",
          flush=True)

    METHOD_KWARGS = {
        "rho0": dict(kappa=1.0, noise_correlation=0.0, query="retimed"),
        "rho1": dict(kappa=1.0, noise_correlation=1.0, query="retimed"),
        "pcbf": dict(kappa=1.0, noise_correlation=1.0, query="same_time"),
    }

    results = {"gamma": args.gamma, "true_mean": true_mean, "true_std": true_std,
               "true_samples_head": true_returns[:200].tolist(), "runs": {}}

    for method in args.methods:
        t0 = _time.time()
        ckpt_log = []
        if method == "bcfm":
            learned = train_bcfm(env, args.gamma, args.seed, args.steps)
        else:
            learned = train_bootstrapped(env, args.gamma, args.seed, args.steps, METHOD_KWARGS[method],
                                          true_mean=true_mean, log_every=args.log_every, log_list=ckpt_log)
        lmean, lstd = float(learned.mean()), float(learned.std())
        bias_pct = 100 * (lmean - true_mean) / true_mean
        w1 = wasserstein_distance(learned, true_returns)
        print(f"[{method}] mean={lmean:.4f} std={lstd:.4f} bias={bias_pct:+.2f}% w1={w1:.4f} "
              f"({_time.time()-t0:.0f}s)", flush=True)
        results["runs"][method] = {
            "learned_mean": lmean, "learned_std": lstd, "bias_pct": bias_pct,
            "w1": float(w1), "learned_samples": learned.tolist(), "ckpt_log": ckpt_log,
        }
        with open(out_path, "w") as f:
            json.dump(results, f)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
