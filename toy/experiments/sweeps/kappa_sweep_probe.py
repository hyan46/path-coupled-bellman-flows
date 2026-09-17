# kappa_sweep_probe.py
"""Kappa-sweep discriminator (math_lead, EVT-20260916-188B02): both original
root-cause candidates (tail-under-representation, pure capacity/smoothing)
are refuted -- batch-size probe was flat, and BCFM (same architecture, real
targets) shows ~0% bias, ruling out pure capacity. Surviving hypothesis:
the per-pass mean error has two loci in the master identity
U = R + gamma*x'_gen - E + kappa*g*(D_hat(Q) - C):
  L1 (generation channel): E[x'_gen] undershoots -- kappa-INDEPENDENT.
  L2 (correction/teacher-read channel): E[D_hat(Q)-C] -- kappa-LINEAR,
      absent when kappa=0, absent in BCFM (no correction term at all).

Sweep kappa in {0, 0.5, 1} at lam=0 (i.e. standard one-step bootstrap,
query=retimed, rho=0 -- unchanged from all earlier solitaire runs), read
the eps_gen plateau. Fit plateau(kappa) = A + B*kappa:
  - A (intercept) = generation-channel share, kappa-independent.
  - B (slope) = correction-channel share, kappa-linear.
No new agent-level code needed -- kappa is already exposed by
create_with_kappa_rho.

Usage:
    python kappa_sweep_probe.py --seed 0 --steps 50000 --log_every 5000
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, ".")
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_models import ode_solve


def measure_eps_gen_now(agent, true_mean, n_samples=4000, seed=0):
    rng = jax.random.PRNGKey(seed)
    eps_succ = jax.random.normal(rng, (n_samples, 1))
    next_states = jnp.zeros((n_samples,), dtype=jnp.int32)
    x_prime = ode_solve(
        agent.model.apply, agent.state.target_params, eps_succ,
        s=next_states, a=None, steps=agent.train_ode_steps,
    )
    gen_mean = float(jnp.mean(x_prime))
    return gen_mean - true_mean, gen_mean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--log_every", type=int, default=5000)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--kappas", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    p.add_argument("--out_path", type=str, default="results/kappa_sweep_probe_solitaire_20260916.json")
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = SolitaireDiceEnv(gamma=args.gamma)
    true_returns = env.sample_theoretical_distribution(n_samples=20000)
    true_mean = float(np.mean(true_returns))
    print(f"true oracle mean: {true_mean:.4f}", flush=True)

    results = {"true_mean": true_mean, "kappas": args.kappas, "runs": {}}
    for kap in args.kappas:
        np.random.seed(args.seed)
        env = SolitaireDiceEnv(gamma=args.gamma)
        env.reset(seed=args.seed)
        agent = JaxCCSWFlowRL.create_with_kappa_rho(
            env=env, batch_size=512, gamma=args.gamma, seed=args.seed,
            kappa=kap, noise_correlation=0.0, query="retimed",
        )
        log = {"steps": [], "eps_gen_pct": []}
        t0 = _time.time()
        for step in range(args.steps + 1):
            if step % args.log_every == 0:
                eps_gen, gen_mean = measure_eps_gen_now(agent, true_mean, seed=args.seed + step)
                log["steps"].append(step)
                log["eps_gen_pct"].append(100 * eps_gen / true_mean)
                print(f"[kappa={kap} step {step:>6}] eps_gen={100*eps_gen/true_mean:+.2f}% "
                      f"({_time.time()-t0:.0f}s elapsed)", flush=True)
            if step < args.steps:
                agent.train_step()
        results["runs"][str(kap)] = log
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        plateau = np.mean(log["eps_gen_pct"][len(log["eps_gen_pct"]) // 2:])
        print(f"kappa={kap} plateau (2nd half mean): {plateau:.2f}%", flush=True)

    # fit plateau = A + B*kappa
    ks = np.array(args.kappas)
    plateaus = np.array([np.mean(results["runs"][str(k)]["eps_gen_pct"]
                                  [len(results["runs"][str(k)]["eps_gen_pct"]) // 2:])
                          for k in args.kappas])
    B, A = np.polyfit(ks, plateaus, 1)
    results["fit"] = {"A_generation_share": A, "B_correction_share_per_kappa": B}
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFIT: plateau(kappa) = {A:.2f} + {B:.2f}*kappa", flush=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
