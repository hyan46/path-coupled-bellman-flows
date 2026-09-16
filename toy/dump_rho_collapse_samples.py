# dump_rho_collapse_samples.py
"""Trains models covering the CC-SW-vs-PCBF family (query=retimed rho=0,
query=retimed rho=1, and query=same_time rho=1 -- the ACTUAL PCBF coupling,
not just "CC-SW at rho=1") and dumps the RAW learned sample arrays plus the
true return law's samples, for direct histogram visualization of the
dispersion-collapse mechanism across all three toy environments.

The confirmed isolation run (reproduce_ccsw_vs_pcbf.py / reproduce_ccsw_rho_
isolation.py) only logged summary statistics (W1, sd) -- this script exists
purely to get the actual sample arrays for plots, on a subset of seeds (not
a new statistical claim -- the statistical claims are already n=5 CRN
confirmed elsewhere).

Usage:
    python dump_rho_collapse_samples.py --envs bernoulli solitaire discrete_mc --seed 0 --steps 50000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from gym_environments.single_state_bernoulli_env import SingleStateBernoulliEnv
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_mc_return_distribution, get_learned_distribution_flow

ENVS = {
    "bernoulli": (lambda: SingleStateBernoulliEnv(gamma=0.5), 0.5, 0, 5000),
    "solitaire": (lambda: SolitaireDiceEnv(gamma=0.9), 0.9, 0, 5000),
    "discrete_mc": (lambda: DiscreteMCEnv(n=20), 0.95, 10, 20000),
}

METHODS = {
    "rho0": dict(kappa=1.0, noise_correlation=0.0, query="retimed"),
    "rho1": dict(kappa=1.0, noise_correlation=1.0, query="retimed"),
    "pcbf": dict(kappa=1.0, noise_correlation=1.0, query="same_time"),
}


def train_and_dump(env_name, method_name, seed, steps, n_eval_samples=4000):
    make_env, gamma, eval_state, gt_samples = ENVS[env_name]
    np.random.seed(seed)
    env = make_env()
    env.reset(seed=seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=seed, **METHODS[method_name]
    )
    for _ in range(steps):
        agent.train_step()

    learned = get_learned_distribution_flow(agent, state=eval_state, n_samples=n_eval_samples)
    true_returns = get_mc_return_distribution(
        env, policy=lambda obs: 0, n_episodes=gt_samples,
        gamma=gamma, start_state=eval_state if env_name == "discrete_mc" else None,
    )
    return np.asarray(learned), np.asarray(true_returns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=list(ENVS.keys()), choices=list(ENVS.keys()))
    p.add_argument("--methods", nargs="+", default=list(METHODS.keys()), choices=list(METHODS.keys()))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--out_dir", type=str, default="results/rho_collapse_samples_20260916")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for env_name in args.envs:
        result = {}
        for method_name in args.methods:
            import time as _time
            t0 = _time.time()
            learned, true_returns = train_and_dump(env_name, method_name, args.seed, args.steps)
            print(f"[{env_name} {method_name}] done in {_time.time()-t0:.0f}s "
                  f"learned_mean={learned.mean():.4f} learned_std={learned.std():.4f} "
                  f"true_mean={true_returns.mean():.4f} true_std={true_returns.std():.4f}",
                  flush=True)
            result[method_name] = {
                "learned": learned.tolist(),
                "true": true_returns.tolist(),
            }
            # checkpoint incrementally
            with open(out_dir / f"{env_name}_samples.json", "w") as f:
                json.dump(result, f)
        print(f"wrote {out_dir / f'{env_name}_samples.json'}", flush=True)


if __name__ == "__main__":
    main()
