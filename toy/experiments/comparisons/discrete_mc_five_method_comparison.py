# discrete_mc_five_method_comparison.py
"""Five-method comparison on discrete_mc at gamma in {0.95, 0.995}:

  rho0        CC-SW           create_with_kappa_rho(kappa=1.0, rho=0.0, query="retimed")
  pcbf        PCBF            create_with_kappa_rho(kappa=1.0, rho=1.0, query="same_time")
  real_bcfm   real BCFM       create_with_kappa_rho(kappa=0.0, rho=1.0, query="same_time")
                               (Value Flows paper Eq 17-18, footnote 4: same eps for
                               successor sample and path -- see real_bcfm.py)
  value_flow  Value Flow      JaxValueFlowRL.create(..., lambda_param=None) -- pure
                               L_DCFM (bcfm_lambda=0), the paper's base distributional
                               bootstrap loss without the BCFM regularizer term.
  floq        scalar TD(0)    plain scalar-critic TD(0) (FQL-style critic architecture)
                               -- only models the mean, no distribution.

All methods share the environment's CORRECTED oracle (env._exact_law(gamma,
kmax=6000), bypassing sample_theoretical_distribution's buggy default kmax=600
which drops ~8.4% of mass at gamma=0.99/0.995 -- see discrete_mc_high_gamma.py).

Usage:
    python discrete_mc_five_method_comparison.py --gammas 0.95 0.995 --seed 0 --steps 50000
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from flax import linen as nn
import optax

sys.path.insert(0, ".")
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from agent.jax_value_flow_agent import JaxValueFlowRL
from jax_evaluation import get_learned_distribution_flow

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required")

EVAL_STATE = 10
KMAX_CORRECTED = 6000
N_STATES = 20

METHOD_KWARGS_CCSW = {
    "rho0": dict(kappa=1.0, noise_correlation=0.0, query="retimed"),
    "pcbf": dict(kappa=1.0, noise_correlation=1.0, query="same_time"),
    "real_bcfm": dict(kappa=0.0, noise_correlation=1.0, query="same_time"),
}
ALL_METHODS = ["rho0", "pcbf", "real_bcfm", "value_flow", "floq"]


def corrected_sampler(env, gamma, n_samples, seed, start_state=EVAL_STATE):
    """Bypasses sample_theoretical_distribution()'s buggy default kmax=600."""
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[start_state]
    return rng.choice(atoms, size=n_samples, p=w / w.sum())


class ScalarV(nn.Module):
    n_states: int
    hidden: int = 128

    @nn.compact
    def __call__(self, s):
        h = nn.Embed(num_embeddings=self.n_states, features=16)(s)
        h = nn.relu(nn.Dense(self.hidden)(h))
        h = nn.relu(nn.Dense(self.hidden)(h))
        return nn.Dense(1)(h).squeeze(-1)


def collect_batch_td0(env, batch_size):
    """One-step transitions via env.reset() per sample -- matches the
    coverage pattern already used by JaxDistributionalFlowRL/JaxValueFlowRL's
    own _sample_batch (env.reset() with no start_state draws a uniform random
    non-terminal state, giving broad state coverage for a 1-step bootstrap)."""
    states, rewards, next_states, dones = [], [], [], []
    for _ in range(batch_size):
        s, _ = env.reset()
        next_obs, r, terminated, truncated, _ = env.step(0)
        states.append(int(s))
        rewards.append(float(r))
        next_states.append(int(next_obs))
        dones.append(float(terminated or truncated))
    return (np.array(states, dtype=np.int32), np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.int32), np.array(dones, dtype=np.float32))


def train_floq(env, gamma, seed, steps, batch_size=512, tau=0.005):
    model = ScalarV(n_states=N_STATES)
    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)
    s0 = jnp.zeros((1,), dtype=jnp.int32)
    params = model.init(init_rng, s0)["params"]
    target_params = params
    tx = optax.adam(5e-3)
    opt_state = tx.init(params)

    def loss_fn(params, target_params, states, rewards, next_states, dones):
        v_next = model.apply({"params": target_params}, next_states)
        target = rewards + gamma * (1 - dones) * jax.lax.stop_gradient(v_next)
        v_pred = model.apply({"params": params}, states)
        return jnp.mean((v_pred - jax.lax.stop_gradient(target)) ** 2)

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    for step in range(steps):
        states, rewards, next_states, dones = collect_batch_td0(env, batch_size)
        loss, grads = grad_fn(params, target_params, jnp.asarray(states),
                               jnp.asarray(rewards), jnp.asarray(next_states),
                               jnp.asarray(dones))
        updates, opt_state = tx.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        target_params = jax.tree_util.tree_map(
            lambda a, b: (1 - tau) * a + tau * b, target_params, params)

    v_final = float(model.apply({"params": params}, jnp.array([EVAL_STATE]))[0])
    return v_final


def run_method(method, env, gamma, seed, steps, n_eval_samples=4000):
    if method in METHOD_KWARGS_CCSW:
        agent = JaxCCSWFlowRL.create_with_kappa_rho(
            env=env, batch_size=512, gamma=gamma, seed=seed, **METHOD_KWARGS_CCSW[method])
        for _ in range(steps):
            agent.train_step()
        learned = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=n_eval_samples)
    elif method == "value_flow":
        agent = JaxValueFlowRL.create(env=env, batch_size=512, gamma=gamma, seed=seed,
                                       lambda_param=None)  # pure DCFM (bcfm_lambda=0)
        for _ in range(steps):
            agent.train_step()
        learned = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=n_eval_samples)
    elif method == "floq":
        v = train_floq(env, gamma, seed, steps)
        learned = np.full(n_eval_samples, v, dtype=np.float64)
    else:
        raise ValueError(method)
    return np.asarray(learned)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gammas", type=float, nargs="+", default=[0.95, 0.995])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    p.add_argument("--out_path", type=str, default="results/discrete_mc_five_method_20260917.json")
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for gamma in args.gammas:
        env = DiscreteMCEnv(n=N_STATES)
        env.reset(seed=args.seed)
        true_returns = corrected_sampler(env, gamma, 20000, seed=args.seed)
        true_mean = float(np.mean(true_returns))
        true_std = float(np.std(true_returns))
        print(f"=== gamma={gamma} CORRECTED oracle mean={true_mean:.4f} std={true_std:.4f} ===", flush=True)

        gamma_results = {"gamma": gamma, "true_mean": true_mean, "true_std": true_std,
                          "true_samples_head": true_returns[:400].tolist(), "runs": {}}

        for method in args.methods:
            t0 = _time.time()
            np.random.seed(args.seed)
            learned = run_method(method, env, gamma, args.seed, args.steps)
            lmean, lstd = float(learned.mean()), float(learned.std())
            bias_pct = 100 * (lmean - true_mean) / true_mean
            w1 = float(wasserstein_distance(learned, true_returns))
            print(f"[gamma={gamma} {method}] mean={lmean:.4f} std={lstd:.4f} "
                  f"bias={bias_pct:+.2f}% w1={w1:.4f} ({_time.time()-t0:.0f}s)", flush=True)
            gamma_results["runs"][method] = {
                "learned_mean": lmean, "learned_std": lstd, "bias_pct": bias_pct,
                "w1": w1, "learned_samples": learned.tolist(),
            }
            all_results[str(gamma)] = gamma_results
            with open(out_path, "w") as f:
                json.dump(all_results, f)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
