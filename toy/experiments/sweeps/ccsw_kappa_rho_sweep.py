# ccsw_kappa_rho_sweep.py
"""CC-SW (query="retimed", the family's native construction) swept over a
kappa x rho grid, at discrete_mc gamma in {0.95, 0.995}, against the
CORRECTED oracle (kmax=6000, bypassing sample_theoretical_distribution's
buggy default kmax=600).

Grid corners/edges recover named methods already run elsewhere:
  kappa=1, rho=0  -> rho0 / plain CC-SW   (see discrete_mc_five_method_comparison.py)
  kappa=1, rho=1  -> PCBF is NOT on this grid (PCBF uses query="same_time",
                     not "retimed" -- this sweep is retimed-only by
                     construction, so it does not reproduce PCBF/real_bcfm
                     even at matching kappa/rho values).

This is a SCREENING-resolution sweep (steps reduced from the headline
5-method comparison's 50k to 20k per cell) to keep total compute tractable
across a 5x5=25-cell grid x 2 gammas = 50 cells. Checkpoints incrementally
(one cell written to disk as soon as it finishes) per this project's
standing rule against losing partial credit on long sweeps.

Usage:
    python ccsw_kappa_rho_sweep.py --gammas 0.95 0.995 --seed 0 --steps 20000
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
from flax import serialization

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
N_STATES = 20
KAPPA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
RHO_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def corrected_sampler(env, gamma, n_samples, seed, start_state=EVAL_STATE):
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[start_state]
    return rng.choice(atoms, size=n_samples, p=w / w.sum())


def save_agent_state(agent, state_path, steps_done):
    state_path = Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "wb") as f:
        f.write(serialization.to_bytes(agent.state))
    with open(state_path.with_suffix(".meta.json"), "w") as f:
        json.dump({"steps_done": steps_done}, f)


def load_agent_state(agent, state_path):
    """Returns steps_done if a checkpoint existed and was loaded, else 0."""
    state_path = Path(state_path)
    meta_path = state_path.with_suffix(".meta.json")
    if not (state_path.exists() and meta_path.exists()):
        return 0
    with open(state_path, "rb") as f:
        agent.state = serialization.from_bytes(agent.state, f.read())
    with open(meta_path) as f:
        return json.load(f)["steps_done"]


def run_cell(env, gamma, seed, steps, kappa, rho, query="retimed", n_eval_samples=4000,
             log_every=0, true_mean=None, on_checkpoint=None, ckpt_log=None, state_path=None):
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=seed,
        kappa=kappa, noise_correlation=rho, query=query,
    )
    start_step = load_agent_state(agent, state_path) if state_path else 0
    if start_step:
        print(f"    resuming from saved state at step={start_step}", flush=True)
    for step in range(start_step, steps):
        agent.train_step()
        if log_every and (step + 1) % log_every == 0:
            l = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=1000)
            bias_pct = 100 * (float(np.mean(l)) - true_mean) / true_mean
            window = agent.total_hist[-log_every:] if log_every else agent.total_hist
            mean_loss = float(np.mean(window)) if window else float("nan")
            if ckpt_log is not None:
                ckpt_log.append({"step": step + 1, "mean": float(np.mean(l)), "bias_pct": bias_pct, "loss": mean_loss})
            print(f"    step={step+1:>8} mean={np.mean(l):.3f} bias={bias_pct:+.2f}% loss={mean_loss:.5f}", flush=True)
            if state_path:
                save_agent_state(agent, state_path, step + 1)
            if on_checkpoint:
                on_checkpoint()
    learned = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=n_eval_samples)
    if state_path:
        save_agent_state(agent, state_path, steps)
    return np.asarray(learned)


def load_existing(out_path):
    if out_path.exists():
        with open(out_path) as f:
            return json.load(f)
    return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gammas", type=float, nargs="+", default=[0.95, 0.995])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--kappa_grid", type=float, nargs="+", default=None,
                    help="override the default 5-point kappa grid")
    p.add_argument("--rho_grid", type=float, nargs="+", default=None,
                    help="override the default 5-point rho grid")
    p.add_argument("--query", type=str, default="retimed", choices=["retimed", "same_time"])
    p.add_argument("--log_every", type=int, default=0,
                    help="checkpoint bias+loss every N steps, write-through to disk each time (0=off)")
    p.add_argument("--ckpt_dir", type=str, default=None,
                    help="if set, save/resume actual agent params here (flax serialization) so a "
                         "later run with a larger --steps continues instead of retraining from scratch")
    p.add_argument("--out_path", type=str, default="results/ccsw_kappa_rho_sweep_20260917.json")
    args = p.parse_args()

    kappa_grid = args.kappa_grid if args.kappa_grid is not None else KAPPA_GRID
    rho_grid = args.rho_grid if args.rho_grid is not None else RHO_GRID

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_results = load_existing(out_path)

    for gamma in args.gammas:
        gkey = str(gamma)
        env = DiscreteMCEnv(n=N_STATES)
        env.reset(seed=args.seed)
        true_returns = corrected_sampler(env, gamma, 20000, seed=args.seed)
        true_mean = float(np.mean(true_returns))
        true_std = float(np.std(true_returns))
        print(f"=== gamma={gamma} CORRECTED oracle mean={true_mean:.4f} std={true_std:.4f} ===", flush=True)

        if gkey not in all_results:
            all_results[gkey] = {
                "gamma": gamma, "true_mean": true_mean, "true_std": true_std,
                "kappa_grid": kappa_grid, "rho_grid": rho_grid, "query": args.query, "cells": {},
            }
        gdata = all_results[gkey]

        for kappa in kappa_grid:
            for rho in rho_grid:
                cell_key = f"k{kappa}_r{rho}"
                prior = gdata["cells"].get(cell_key, {})
                if prior.get("done") and prior.get("steps_completed", 0) >= args.steps:
                    print(f"[gamma={gamma} kappa={kappa} rho={rho}] already done for steps={args.steps}, skipping",
                          flush=True)
                    continue
                t0 = _time.time()
                np.random.seed(args.seed)
                # preserve any partial ckpt_log from an earlier interrupted run of this
                # cell -- new checkpoints APPEND, they don't overwrite prior progress
                ckpt_log = gdata["cells"].get(cell_key, {}).get("ckpt_log", [])
                gdata["cells"][cell_key] = {"kappa": kappa, "rho": rho, "ckpt_log": ckpt_log, "done": False}
                state_path = None
                if args.ckpt_dir:
                    state_path = Path(args.ckpt_dir) / f"{args.query}_k{kappa}_r{rho}_g{gamma}_s{args.seed}.msgpack"

                def on_checkpoint():
                    with open(out_path, "w") as f:
                        json.dump(all_results, f)

                learned = run_cell(env, gamma, args.seed, args.steps, kappa, rho, query=args.query,
                                    log_every=args.log_every, true_mean=true_mean,
                                    on_checkpoint=on_checkpoint, ckpt_log=ckpt_log, state_path=state_path)
                lmean, lstd = float(learned.mean()), float(learned.std())
                bias_pct = 100 * (lmean - true_mean) / true_mean
                w1 = float(wasserstein_distance(learned, true_returns))
                print(f"[gamma={gamma} kappa={kappa} rho={rho} query={args.query}] mean={lmean:.4f} std={lstd:.4f} "
                      f"bias={bias_pct:+.2f}% w1={w1:.4f} ({_time.time()-t0:.0f}s)", flush=True)
                gdata["cells"][cell_key] = {
                    "kappa": kappa, "rho": rho, "learned_mean": lmean, "learned_std": lstd,
                    "bias_pct": bias_pct, "w1": w1, "ckpt_log": ckpt_log, "done": True,
                    "steps_completed": args.steps,
                }
                # checkpoint incrementally -- one cell at a time, never lose partial credit
                with open(out_path, "w") as f:
                    json.dump(all_results, f)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
