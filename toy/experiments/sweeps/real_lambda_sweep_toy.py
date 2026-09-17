# real_lambda_sweep_toy.py
"""Real-lambda PCBF target on the toy envs (bernoulli/solitaire/discrete_mc), rho=1 only
(the paper's own construction -- JaxDistributionalFlowRL draws a single shared eps, no
rho concept exists in this class at all; rho=1 is the literal paper-faithful setting, not
a sweep choice). Companion to the CliffWalking (e14) and Maintenance (e27) real-lambda
grids -- this fills in the toy-env leg of the "all environments" real-lambda campaign.

All 3 toy envs are Discrete(1) (confirmed via probe), so JaxDistributionalFlowRL's
bootstrap_next_action ambiguity for multi-action envs never applies here.

Usage:
    python real_lambda_sweep_toy.py --envs bernoulli solitaire discrete_mc --seeds 5
"""
import argparse
import json
import time as _time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/diagnostics")

from reproduce_ccsw_vs_pcbf import ENVS
from agent.jax_agent import JaxDistributionalFlowRL
from jax_evaluation import get_mc_return_distribution, get_learned_distribution_flow

from scipy.stats import wasserstein_distance


def train_and_eval_lambda(env_name, lam_ratio, seed, steps, n_eval_samples=2000):
    make_env, gamma, eval_state, gt_samples = ENVS[env_name]
    lam = lam_ratio * gamma
    np.random.seed(seed)
    env = make_env()
    env.reset(seed=seed)
    agent = JaxDistributionalFlowRL.create(
        env=env, batch_size=512, gamma=gamma, lambda_param=lam, seed=seed,
    )
    for _ in range(steps):
        agent.train_step()

    if env_name == "discrete_mc":
        w1s = []
        for st in range(1, env.n - 1):
            learned_s = get_learned_distribution_flow(agent, state=st, n_samples=n_eval_samples)
            true_s = get_mc_return_distribution(
                env, policy=lambda obs: 0, n_episodes=gt_samples, gamma=gamma, start_state=st,
            )
            w1s.append(wasserstein_distance(learned_s, true_s))
        return float(np.mean(w1s))

    learned = get_learned_distribution_flow(agent, state=eval_state, n_samples=n_eval_samples)
    true_returns = get_mc_return_distribution(
        env, policy=lambda obs: 0, n_episodes=gt_samples, gamma=gamma, start_state=None,
    )
    return wasserstein_distance(learned, true_returns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--envs", nargs="+", default=list(ENVS.keys()), choices=list(ENVS.keys()))
    p.add_argument("--lam_ratios", nargs="+", type=float, default=[0.0, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed_offset", type=int, default=0)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--out_dir", type=str, default="results_real_lambda_toy")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Real-lambda (rho=1, paper-faithful) sweep: envs={args.envs} "
          f"lam_ratios={args.lam_ratios} seeds={args.seed_offset}..{args.seed_offset+args.seeds-1} "
          f"steps={args.steps}\n", flush=True)

    results = {}
    for env_name in args.envs:
        results[env_name] = {}
        for lr in args.lam_ratios:
            w1s = []
            for seed in range(args.seed_offset, args.seed_offset + args.seeds):
                _t0 = _time.time()
                w1 = train_and_eval_lambda(env_name, lr, seed, args.steps)
                _t1 = _time.time()
                print(f"  [{env_name} lam_ratio={lr} seed={seed}] W1={w1:.4f} ({_t1-_t0:.0f}s)", flush=True)
                w1s.append(w1)
            results[env_name][str(lr)] = w1s
            print(f"{env_name:<14} lam_ratio={lr:<6} mean W1={np.mean(w1s):.4f}", flush=True)

    out_path = out_dir / f"real_lambda_toy_results_seed{args.seed_offset}.json"
    with open(out_path, "w") as f:
        json.dump({"seeds": args.seeds, "seed_offset": args.seed_offset,
                    "steps": args.steps, "lam_ratios": args.lam_ratios, "results": results}, f, indent=2)
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
