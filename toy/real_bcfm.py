# real_bcfm.py
"""The ACTUAL BCFM from the Value Flows paper (ICLR 2026, Eq 17-18):
Bootstrapped Conditional Flow Matching. z_TD^1 = r + gamma*z^1 (z^1 = the
target network's own bootstrapped successor sample), z_TD^t = t*z_TD^1 +
(1-t)*eps, loss = ||v(z_TD^t|t,s,a) - (z_TD^1 - eps)||^2. Footnote 4: the
SAME eps is used for z^1 and z_TD^t -- i.e. eps_succ = eps_path exactly
(rho=1), not independent. Combined with the direct-time (not retimed)
query, this is EXACTLY create_with_kappa_rho(kappa=0.0,
noise_correlation=1.0, query="same_time") in this project's own
vocabulary -- PCBF's coupling with the distributional correction term
stripped out. No new agent-level code needed.

This is NOT the same thing as the "bcfm_no_bootstrap.py"/"train_bcfm"
functions used earlier today under a self-invented, incorrect meaning of
"BCFM" (an oracle-fed, no-bootstrap direct-fit diagnostic) -- that script
should be renamed, not confused with this one.

Usage:
    python real_bcfm.py --env solitaire --seed 0 --steps 50000
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_learned_distribution_flow

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy required")

EVAL_STATE_DMC = 10
KMAX_CORRECTED = 6000


def true_mean_solitaire():
    return (5 / 6) / (1 - (5 / 6) * 0.9)


def true_samples_solitaire(n, seed=0):
    rng = np.random.default_rng(seed)
    gamma, p_fail = 0.9, 1 / 6
    u = rng.random(n)
    k = np.floor(np.log(1 - u) / np.log(1 - p_fail)).astype(int)
    return (1 - gamma ** k) / (1 - gamma)


def true_samples_discrete_mc(env, gamma, n, seed=0, state=EVAL_STATE_DMC):
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[state]
    return rng.choice(atoms, size=n, p=w / w.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["solitaire", "discrete_mc"], required=True)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--out_path", type=str, default=None)
    args = p.parse_args()

    if args.env == "solitaire":
        gamma = args.gamma or 0.9
        env = SolitaireDiceEnv(gamma=gamma)
        eval_state = 0
        true_mean = true_mean_solitaire()
        true_returns = true_samples_solitaire(20000, seed=args.seed)
    else:
        gamma = args.gamma or 0.95
        env = DiscreteMCEnv(n=20)
        eval_state = EVAL_STATE_DMC
        true_returns = true_samples_discrete_mc(env, gamma, 20000, seed=args.seed)
        true_mean = float(true_returns.mean())

    out_path = Path(args.out_path or f"results/real_bcfm_{args.env}_g{gamma}_20260917.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"env={args.env} gamma={gamma} true_mean={true_mean:.4f}", flush=True)

    np.random.seed(args.seed)
    env.reset(seed=args.seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=args.seed,
        kappa=0.0, noise_correlation=1.0, query="same_time",
    )
    t0 = _time.time()
    for step in range(args.steps):
        agent.train_step()
        if step % 5000 == 0:
            print(f"[step {step}] ({_time.time()-t0:.0f}s)", flush=True)

    learned = get_learned_distribution_flow(agent, state=eval_state, n_samples=4000)
    lmean, lstd = float(learned.mean()), float(learned.std())
    bias_pct = 100 * (lmean - true_mean) / true_mean
    w1 = wasserstein_distance(learned, true_returns)
    print(f"REAL BCFM [{args.env} gamma={gamma}]: mean={lmean:.4f} std={lstd:.4f} "
          f"bias={bias_pct:+.2f}% w1={w1:.4f}", flush=True)

    with open(out_path, "w") as f:
        json.dump({"env": args.env, "gamma": gamma, "true_mean": true_mean,
                    "learned_mean": lmean, "learned_std": lstd,
                    "bias_pct": bias_pct, "w1": float(w1),
                    "learned_samples": learned.tolist()}, f)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
