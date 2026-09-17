"""freq1 gamma-contraction + floor diagnostic (EVT-20260905-7C6639).

Reproduces dsf-transform's FourRooms diagnostic on our toys: train with the
target FROZEN for E gradient steps, then hard-swap (one "refresh"); at
checkpoint refresh-counts measure mean-bias against the exact law. Their
finding: bias tracks R0*gamma^n for ~20-30 refreshes then flattens into a
floor ~10-13x above the theory curve.

Pre-stated analysis recipe (fixed before any run):
- fit log(mean_abs_bias) vs n on checkpoints n in {5,10,15,20,30};
  rate reported as gamma_fit = exp(slope).
- floor = mean bias over n in {150,200,300}; ratio = floor / (R0*gamma^200).
- MEASUREMENT-NOISE GUARD: our oracle is SAMPLED (theirs is closed form), so
  each run records oracle_se (large cached oracle draw, 10x gt_samples) and
  learned_se per checkpoint; a "floor" below ~2x the combined SE is reported
  as "below measurement resolution", not a floor.
Arms: same_time k=1 (PCBF), retimed k=1 (CC-SW), retimed k=0.5 (shrunk),
retimed k=0 (the relay called this "PCBF" -- known cross-project mislabel,
kept as its own arm so both readings are covered). rho=0, seed 0.
gamma is per-env (bernoulli 0.5, solitaire 0.9, discrete_mc 0.95), recorded.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np

import sys
sys.path.insert(0, ".")

from reproduce_ccsw_vs_pcbf import ENVS
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_mc_return_distribution, get_learned_distribution_flow
from scipy.stats import wasserstein_distance

CHECKPOINTS = [5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 200, 300]
E_STEPS = 16          # grad steps per refresh (peer: n_steps_train=16)
N_LEARNED = 8000      # learned samples/state (SE ~ sd/89)
ORACLE_MULT = 10      # oracle draw = 10x env gt_samples, cached per run


def hard_swap(agent):
    agent.state = agent.state.replace(target_params=agent.state.params)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=list(ENVS.keys()))
    p.add_argument("--query", required=True, choices=["same_time", "retimed"])
    p.add_argument("--kappa", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rho", type=float, default=0.0)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    args = p.parse_args()

    make_env, gamma, eval_state, gt_samples = ENVS[args.env]
    np.random.seed(args.seed)
    env = make_env()
    env.reset(seed=args.seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=args.seed,
        kappa=args.kappa, noise_correlation=args.rho, query=args.query,
        tau=0.0,  # target NEVER moves via Polyak; refresh is the hard swap only
    )
    states = list(range(1, env.n - 1)) if args.env == "discrete_mc" else [eval_state]

    oracle = {}
    for st in states:
        s0 = get_mc_return_distribution(
            env, policy=lambda obs: 0, n_episodes=gt_samples * ORACLE_MULT,
            gamma=gamma, start_state=(st if args.env == "discrete_mc" else None))
        oracle[st] = (float(np.mean(s0)), float(np.std(s0, ddof=1) / np.sqrt(len(s0))), s0)

    out = {"env": args.env, "gamma": gamma, "query": args.query, "kappa": args.kappa, "rho": args.rho,
           "seed": args.seed, "e_steps": E_STEPS, "n_learned": N_LEARNED,
           "oracle_mult": ORACLE_MULT,
           "oracle_se_mean": float(np.mean([v[1] for v in oracle.values()])),
           "checkpoints": [], "status": "running"}

    def flush():
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, args.out)

    t0 = time.time()
    n_done = 0
    for ck in args.checkpoints:
        while n_done < ck:
            for _ in range(E_STEPS):
                agent.train_step()
            hard_swap(agent)
            n_done += 1
        biases, w1s, lses = [], [], []
        for st in states:
            learned = get_learned_distribution_flow(agent, state=st, n_samples=N_LEARNED)
            mu_o, se_o, s0 = oracle[st]
            biases.append(float(np.mean(learned) - mu_o))
            lses.append(float(np.std(learned, ddof=1) / np.sqrt(len(learned))))
            w1s.append(float(wasserstein_distance(learned, s0)))
        out["checkpoints"].append({
            "n_refresh": ck, "steps": n_done * E_STEPS,
            "mean_abs_bias": float(np.mean(np.abs(biases))),
            "mean_signed_bias": float(np.mean(biases)),
            "bias_per_state": biases, "w1_mean": float(np.mean(w1s)),
            "learned_se_mean": float(np.mean(lses)), "secs": time.time() - t0})
        flush()
        print(f"[{args.env} {args.query} k={args.kappa}] n={ck} "
              f"|bias|={out['checkpoints'][-1]['mean_abs_bias']:.5f} "
              f"W1={out['checkpoints'][-1]['w1_mean']:.4f}", flush=True)
    out["status"] = "ok"
    flush()
    print(f"done in {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
