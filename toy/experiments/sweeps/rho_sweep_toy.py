# rho_sweep_toy.py
"""Checks whether PCBF's canonical rho=1 (shared noise) is actually its own
best rho, on the toy environments -- the same question explorer3 answered
for CliffWalking (finding: PCBF's own best config uses rho=0, not rho=1,
because same_time's W1 rises monotonically with rho at kappa=1 on that
env). Sweeps query=same_time at kappa=1 across rho in {0,0.25,0.5,0.75,1.0}
on bernoulli/solitaire/discrete_mc, to see if the same pattern (or a
different one) holds here.

Deliberately does NOT re-sweep CC-SW/retimed -- that side's canonical
result (rho=0) is already established from tonight's replicated recreation
run; this only checks whether PCBF's own canonical point is representative.

AMENDED 2026-09-04 (M168 joint kappa-rho derivation, EVT-20260904-84E9D2):
the retimed pass IS now wanted -- run with --query retimed. The paragraph
above described the original same_time-only scope and is superseded for
that purpose. The script now also records dispersion statistics (learned
vs exact sd, per eval state) at the standard eval resolution (ode 50) and
at 8x (ode 400) so the SIGN of any dispersion gap is not an integrator
artifact, and it streams results to disk after every cell instead of one
write at the end.

Reuses reproduce_ccsw_vs_pcbf.py's ENVS dict and eval logic (exact law for
discrete_mc, 18-state average, CRN seeding) rather than duplicating it.

Usage:
    python rho_sweep_toy.py --envs bernoulli --rhos 0.0 0.5 1.0 --seeds 3
"""
import argparse
import json
import os
import time as _time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/diagnostics")

from reproduce_ccsw_vs_pcbf import ENVS
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_mc_return_distribution, get_learned_distribution_flow

from scipy.stats import wasserstein_distance


def _dispersion_stats(learned, true_s):
    return {"sd_learned": float(np.std(learned, ddof=1)),
            "sd_true": float(np.std(true_s, ddof=1)),
            "mean_learned": float(np.mean(learned)),
            "mean_true": float(np.mean(true_s))}


def _eval_hi_res(agent, state, n_samples, ode_steps=400):
    saved = agent.eval_ode_steps
    agent.eval_ode_steps = ode_steps
    try:
        return get_learned_distribution_flow(agent, state=state, n_samples=n_samples)
    finally:
        agent.eval_ode_steps = saved


def train_and_eval_rho(env_name, rho, seed, steps, query="same_time", kappa=1.0, n_eval_samples=2000):
    make_env, gamma, eval_state, gt_samples = ENVS[env_name]
    np.random.seed(seed)
    env = make_env()
    env.reset(seed=seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=seed,
        kappa=kappa, noise_correlation=rho, query=query,
    )
    for _ in range(steps):
        agent.train_step()

    # NOTE: the learned->true eval order below is the ORIGINAL order and must
    # stay: if the exact-law sampler consumes the global numpy stream, changing
    # order would break bit-reproduction of the stored same_time results. The
    # hi-res dispersion eval (jax PRNG only, no numpy) runs after both.
    if env_name == "discrete_mc":
        w1s, disp50, disp400 = [], [], []
        for st in range(1, env.n - 1):
            learned_s = get_learned_distribution_flow(agent, state=st, n_samples=n_eval_samples)
            true_s = get_mc_return_distribution(
                env, policy=lambda obs: 0, n_episodes=gt_samples, gamma=gamma, start_state=st,
            )
            w1s.append(wasserstein_distance(learned_s, true_s))
            disp50.append(_dispersion_stats(learned_s, true_s))
            disp400.append(_dispersion_stats(_eval_hi_res(agent, st, n_eval_samples), true_s))
        return {"w1": float(np.mean(w1s)), "w1_per_state": [float(v) for v in w1s],
                "dispersion_ode50": disp50, "dispersion_ode400": disp400}

    learned = get_learned_distribution_flow(agent, state=eval_state, n_samples=n_eval_samples)
    true_returns = get_mc_return_distribution(
        env, policy=lambda obs: 0, n_episodes=gt_samples, gamma=gamma, start_state=None,
    )
    return {"w1": float(wasserstein_distance(learned, true_returns)),
            "dispersion_ode50": [_dispersion_stats(learned, true_returns)],
            "dispersion_ode400": [_dispersion_stats(_eval_hi_res(agent, eval_state, n_eval_samples), true_returns)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--envs", nargs="+", default=list(ENVS.keys()), choices=list(ENVS.keys()))
    p.add_argument("--rhos", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed_offset", type=int, default=0)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--out_dir", type=str, default="results_rho_sweep")
    p.add_argument("--query", choices=["same_time", "retimed"], default="same_time")
    p.add_argument("--kappa", type=float, default=1.0)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"rho_sweep_results_{args.query}_seed{args.seed_offset}.json"

    print(f"CC-SW ({args.query}, kappa=1) rho sweep: envs={args.envs} rhos={args.rhos} "
          f"seeds={args.seed_offset}..{args.seed_offset+args.seeds-1} steps={args.steps}\n", flush=True)

    payload = {"seeds": args.seeds, "seed_offset": args.seed_offset, "query": args.query, "kappa": args.kappa,
               "steps": args.steps, "rhos": args.rhos, "results": {}, "cells": {}}

    def _flush():
        tmp = out_path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, out_path)

    for env_name in args.envs:
        payload["results"].setdefault(env_name, {})
        for rho in args.rhos:
            w1s = []
            for seed in range(args.seed_offset, args.seed_offset + args.seeds):
                _t0 = _time.time()
                cell = train_and_eval_rho(env_name, rho, seed, args.steps, query=args.query, kappa=args.kappa)
                _t1 = _time.time()
                cell["secs"] = _t1 - _t0
                print(f"  [{env_name} rho={rho} seed={seed} {args.query}] W1={cell['w1']:.4f} ({cell['secs']:.0f}s)", flush=True)
                w1s.append(cell["w1"])
                payload["cells"][f"{env_name}|rho={rho}|seed={seed}"] = cell
                payload["results"][env_name][str(rho)] = w1s
                _flush()
            print(f"{env_name:<14} rho={rho:<6} mean W1={np.mean(w1s):.4f}", flush=True)
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
