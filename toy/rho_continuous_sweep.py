# rho_continuous_sweep.py
"""Continuous sweep of rho (noise_correlation) from 0 to 1, holding
kappa=1 and query="retimed" fixed -- extends the confirmed rho=0-vs-rho=1
isolation result (n=5 CRN, both endpoints only) to the full path in between.

For each rho value, trains one model and records:
  - mean(learned) and mean(true) -- tests Theorem 8's "no mean bias" claim
    CONTINUOUSLY across rho, not just at the two endpoints.
  - std(learned) -- the dispersion-collapse profile across rho.
  - W1(learned, true) -- overall fit quality across rho.

Single seed per rho value (illustrative/first-pass sweep, matching this
project's seed-0-screen-first convention) -- checkpointed incrementally
after every rho value so a partial run still has full credit.

Usage:
    python rho_continuous_sweep.py --envs bernoulli --seed 0 --steps 50000 \
        --rhos 0.0 0.2 0.4 0.6 0.8 1.0
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from gym_environments.single_state_bernoulli_env import SingleStateBernoulliEnv
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_mc_return_distribution, get_learned_distribution_flow

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required: pip install scipy")

ENVS = {
    "bernoulli": (lambda: SingleStateBernoulliEnv(gamma=0.5), 0.5, 0, 5000),
    "solitaire": (lambda: SolitaireDiceEnv(gamma=0.9), 0.9, 0, 5000),
    "discrete_mc": (lambda: DiscreteMCEnv(n=20), 0.95, 10, 20000),
}


def train_and_eval(env_name, rho, seed, steps, n_eval_samples=4000):
    make_env, gamma, eval_state, gt_samples = ENVS[env_name]
    np.random.seed(seed)
    env = make_env()
    env.reset(seed=seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=seed,
        kappa=1.0, noise_correlation=float(rho), query="retimed",
    )
    for _ in range(steps):
        agent.train_step()

    if env_name == "discrete_mc":
        learned_all, w1s = [], []
        for st in range(1, env.n - 1):
            learned_s = get_learned_distribution_flow(agent, state=st, n_samples=n_eval_samples)
            true_s = get_mc_return_distribution(
                env, policy=lambda obs: 0, n_episodes=gt_samples, gamma=gamma, start_state=st)
            w1s.append(wasserstein_distance(learned_s, true_s))
            learned_all.append(learned_s)
        learned = np.concatenate(learned_all)
        return float(np.mean(w1s)), float(learned.mean()), float(learned.std())

    learned = get_learned_distribution_flow(agent, state=eval_state, n_samples=n_eval_samples)
    true_returns = get_mc_return_distribution(
        env, policy=lambda obs: 0, n_episodes=gt_samples, gamma=gamma, start_state=None)
    w1 = wasserstein_distance(learned, true_returns)
    return float(w1), float(learned.mean()), float(learned.std()), float(true_returns.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=list(ENVS.keys()), choices=list(ENVS.keys()))
    p.add_argument("--rhos", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--out_dir", type=str, default="results/rho_continuous_sweep_20260916")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for env_name in args.envs:
        results = {"rhos": [], "w1": [], "learned_mean": [], "learned_std": [], "true_mean": None}
        out_path = out_dir / f"{env_name}_sweep.json"
        for rho in args.rhos:
            t0 = _time.time()
            out = train_and_eval(env_name, rho, args.seed, args.steps)
            if len(out) == 4:
                w1, lmean, lstd, tmean = out
                results["true_mean"] = tmean
            else:
                w1, lmean, lstd = out
            results["rhos"].append(rho)
            results["w1"].append(w1)
            results["learned_mean"].append(lmean)
            results["learned_std"].append(lstd)
            print(f"[{env_name} rho={rho}] W1={w1:.4f} mean={lmean:.4f} std={lstd:.4f} "
                  f"({_time.time()-t0:.0f}s)", flush=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
        print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
