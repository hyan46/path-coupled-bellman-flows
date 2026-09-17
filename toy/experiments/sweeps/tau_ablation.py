# tau_ablation.py
"""Joint kappa x tau grid (rho=0, query="retimed" fixed -- the pure CC-SW
axis). tau=0.005 is the fixed value used in every other run today; this
tests whether target-network update rate is an independent lever on bias,
and whether its effect interacts with kappa.

Usage:
    python tau_ablation.py --gamma 0.995 --seed 0 --steps 50000
    python tau_ablation.py --gamma 0.995 --seed 1 --kappa_grid 0.0 0.5 1.0 --tau_grid 0.001 0.005 0.02 0.05 0.1
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_learned_distribution_flow

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required")

EVAL_STATE = 10
KMAX_CORRECTED = 6000
TAU_GRID = [0.001, 0.005, 0.02, 0.05, 0.1]
KAPPA_GRID = [1.0]  # default: pure CC-SW only, kept for backward compat


def corrected_sampler(env, gamma, n_samples, seed, start_state=EVAL_STATE):
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[start_state]
    return rng.choice(atoms, size=n_samples, p=w / w.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--n_eval_samples", type=int, default=4000)
    p.add_argument("--kappa_grid", type=float, nargs="+", default=None)
    p.add_argument("--tau_grid", type=float, nargs="+", default=None)
    p.add_argument("--out_path", type=str, default="results/tau_ablation_20260917.json")
    args = p.parse_args()

    kappa_grid = args.kappa_grid if args.kappa_grid is not None else KAPPA_GRID
    tau_grid = args.tau_grid if args.tau_grid is not None else TAU_GRID

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)

    env = DiscreteMCEnv(n=20)
    env.reset(seed=args.seed)
    true_returns = corrected_sampler(env, args.gamma, 20000, seed=args.seed)
    true_mean = float(np.mean(true_returns))
    print(f"=== gamma={args.gamma} oracle mean={true_mean:.4f} ===", flush=True)

    results.setdefault("meta", {"gamma": args.gamma, "true_mean": true_mean,
                                  "kappa_grid": kappa_grid, "tau_grid": tau_grid})
    results.setdefault("cells", {})

    for kappa in kappa_grid:
        for tau in tau_grid:
            cell_key = f"k{kappa}_tau{tau}"
            if cell_key in results["cells"]:
                continue
            t0 = _time.time()
            np.random.seed(args.seed)
            env.reset(seed=args.seed)
            agent = JaxCCSWFlowRL.create_with_kappa_rho(
                env=env, batch_size=512, gamma=args.gamma, seed=args.seed,
                kappa=kappa, noise_correlation=0.0, query="retimed", tau=tau)
            for _ in range(args.steps):
                agent.train_step()
            learned = np.asarray(get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=args.n_eval_samples))
            lmean, lstd = float(learned.mean()), float(learned.std())
            bias_pct = 100 * (lmean - true_mean) / true_mean
            w1 = float(wasserstein_distance(learned, true_returns))
            print(f"[kappa={kappa} tau={tau}] mean={lmean:.4f} bias={bias_pct:+.2f}% w1={w1:.4f} "
                  f"({_time.time()-t0:.0f}s)", flush=True)
            results["cells"][cell_key] = {"kappa": kappa, "tau": tau, "learned_mean": lmean,
                                            "learned_std": lstd, "bias_pct": bias_pct, "w1": w1}
            with open(out_path, "w") as f:
                json.dump(results, f)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
