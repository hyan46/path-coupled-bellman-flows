# batch_size_probe.py
"""Batch-size probe (math_lead, EVT-20260916-F3C502): discriminates between
the two remaining root-cause candidates on the FIELD side (integrator
level-up is now dead as a fix, confirmed by the retrain null result).

Trains solitaire rho0 (kappa=1, query=retimed) at 1x, 2x, 4x the default
batch size (512/1024/2048) and logs the eps_gen plateau (mean of generated
successor samples minus true oracle mean, same measurement as
measure_eps_gen.py) for each.

  - Plateau MOVES with batch size -> tail under-representation in the loss
    (each batch under-samples the rare long-run tail; larger batches see
    more of it) is the mechanism -> fix is a tail-upweighted loss.
  - Plateau STAYS FLAT across batch size -> capacity/smoothing transport
    bias (the network structurally can't represent the tail regardless of
    how often it's seen) is the mechanism -> fix is architectural, not a
    reweighting.

Usage:
    python batch_size_probe.py --seed 0 --steps 50000 --log_every 5000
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
    p.add_argument("--batch_sizes", nargs="+", type=int, default=[512, 1024, 2048])
    p.add_argument("--out_path", type=str, default="results/batch_size_probe_solitaire_20260916.json")
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = SolitaireDiceEnv(gamma=args.gamma)
    true_returns = env.sample_theoretical_distribution(n_samples=20000)
    true_mean = float(np.mean(true_returns))
    print(f"true oracle mean: {true_mean:.4f}", flush=True)

    results = {"true_mean": true_mean, "batch_sizes": args.batch_sizes, "runs": {}}
    for bs in args.batch_sizes:
        np.random.seed(args.seed)
        env = SolitaireDiceEnv(gamma=args.gamma)
        env.reset(seed=args.seed)
        agent = JaxCCSWFlowRL.create_with_kappa_rho(
            env=env, batch_size=bs, gamma=args.gamma, seed=args.seed,
            kappa=1.0, noise_correlation=0.0, query="retimed",
        )
        log = {"steps": [], "eps_gen_pct": []}
        t0 = _time.time()
        for step in range(args.steps + 1):
            if step % args.log_every == 0:
                eps_gen, gen_mean = measure_eps_gen_now(agent, true_mean, seed=args.seed + step)
                log["steps"].append(step)
                log["eps_gen_pct"].append(100 * eps_gen / true_mean)
                print(f"[batch={bs} step {step:>6}] eps_gen={100*eps_gen/true_mean:+.2f}% "
                      f"({_time.time()-t0:.0f}s elapsed)", flush=True)
            if step < args.steps:
                agent.train_step()
        results["runs"][str(bs)] = log
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        plateau = np.mean(log["eps_gen_pct"][len(log["eps_gen_pct"]) // 2:])
        print(f"batch={bs} plateau (2nd half mean): {plateau:.2f}%", flush=True)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
