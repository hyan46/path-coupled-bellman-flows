# retrain_hi_integrator.py
"""Full retrain with train_ode_steps raised 10x, per math_lead's decomposition
test (EVT-20260916-169818): predicted new standing mean bias on solitaire
rho0 is -11.5% (from -19.3% at the default 20 steps), since integration
coarseness contributes a -0.6%/pass share (delta_int) that a fixed-model
eps_gen measurement structurally cannot see -- only retraining with the
better integrator reveals it.

train_ode_steps must be overridden BEFORE the first train_step() call --
the jitted train step is built lazily on first call and caches ode_steps
in its closure (jax_agent.py:329-332); setting the field after that point
has no effect.

Usage:
    python retrain_hi_integrator.py --seed 0 --steps 50000 --ode_steps 200
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_mc_return_distribution, get_learned_distribution_flow


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--ode_steps", type=int, default=200, help="10x the default 20")
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--out_path", type=str, default="results/retrain_hi_integrator_solitaire_20260916.json")
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    env = SolitaireDiceEnv(gamma=args.gamma)
    env.reset(seed=args.seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=args.gamma, seed=args.seed,
        kappa=1.0, noise_correlation=0.0, query="retimed",
    )
    agent.train_ode_steps = args.ode_steps  # BEFORE first train_step() call

    t0 = _time.time()
    for step in range(args.steps):
        agent.train_step()
        if step % 5000 == 0:
            print(f"[step {step}] ({_time.time()-t0:.0f}s elapsed)", flush=True)

    learned = get_learned_distribution_flow(agent, state=0, n_samples=4000)
    true_returns = env.sample_theoretical_distribution(n_samples=20000)
    learned_mean = float(np.mean(learned))
    true_mean = float(np.mean(true_returns))
    bias_pct = 100 * (learned_mean - true_mean) / true_mean

    result = {
        "ode_steps": args.ode_steps, "steps": args.steps, "seed": args.seed,
        "learned_mean": learned_mean, "learned_std": float(np.std(learned)),
        "true_mean": true_mean, "true_std": float(np.std(true_returns)),
        "bias_pct": bias_pct,
    }
    print(f"learned_mean={learned_mean:.4f} true_mean={true_mean:.4f} bias={bias_pct:+.2f}% "
          f"(prediction: -11.5%, default-integrator baseline: -19.3%)", flush=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
