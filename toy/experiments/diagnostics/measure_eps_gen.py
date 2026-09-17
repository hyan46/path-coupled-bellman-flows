# measure_eps_gen.py
"""D2 (math_lead, EVT-20260916-FB229E): the cheapest decisive test between
the two mean-bias mechanisms on solitaire.

Trains a normal rho0 solitaire agent (kappa=1, noise_correlation=0,
query="retimed" -- same config as the confirmed isolation runs) and, every
`log_every` steps, measures eps_gen DIRECTLY: draws a batch of successor
samples the exact same way the training loop does (ode_solve on the
CURRENT target network, same eps construction), and compares their mean to
the environment's EXACT oracle return mean (sample_theoretical_distribution
-- no MC/estimation error, this env has a closed form).

  eps_gen(step) = mean(generated successor samples at this step)
                  - true oracle mean

Mechanism A (transient, no standing error) predicts eps_gen ~ 0 throughout
training -- the bias is purely "hasn't propagated enough sweeps yet."
Mechanism B (amplified standing generation error) predicts eps_gen stays
near a roughly CONSTANT nonzero value (~-2% of true mean, per math_lead's
closed form) even once training has otherwise stabilized.

Usage:
    python measure_eps_gen.py --seed 0 --steps 50000 --log_every 2000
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


def measure_eps_gen_now(agent, env, true_mean, n_samples=4000, seed=0, ode_steps=None):
    """Replicates the training loop's own x_prime generation exactly:
    rho=0 -> eps_succ is independent noise (eps_aux), ode_solve on the
    CURRENT target_params, next_states = the single eval state (this env
    is single-state / Discrete(1)). ode_steps defaults to the agent's own
    train_ode_steps (matching the training loop); pass a larger value to
    test whether Euler-integration coarseness explains the bias (math_lead
    follow-up, EVT-20260916-D3AD92: if a 10x-steps integrator closes the
    gap, integration bias IS eps_gen and raising train_ode_steps is the
    fix; if it doesn't move, the learned field itself carries the bias)."""
    steps = ode_steps if ode_steps is not None else agent.train_ode_steps
    rng = jax.random.PRNGKey(seed)
    eps_succ = jax.random.normal(rng, (n_samples, 1))  # rho=0: pure independent noise
    next_states = jnp.zeros((n_samples,), dtype=jnp.int32)
    x_prime = ode_solve(
        agent.model.apply, agent.state.target_params, eps_succ,
        s=next_states, a=None, steps=steps,
    )
    gen_mean = float(jnp.mean(x_prime))
    return gen_mean - true_mean, gen_mean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--log_every", type=int, default=2000)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--out_path", type=str, default="results/eps_gen_solitaire_20260916.json")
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

    true_returns = env.sample_theoretical_distribution(n_samples=20000)
    true_mean = float(np.mean(true_returns))
    print(f"true oracle mean: {true_mean:.4f}", flush=True)

    hi_steps = agent.train_ode_steps * 10
    log = {"steps": [], "eps_gen": [], "eps_gen_pct": [], "gen_mean": [], "true_mean": true_mean,
           "eps_gen_hi": [], "eps_gen_hi_pct": [], "gen_mean_hi": [],
           "train_ode_steps": agent.train_ode_steps, "hi_ode_steps": hi_steps}
    t0 = _time.time()
    for step in range(args.steps + 1):
        if step % args.log_every == 0:
            eps_gen, gen_mean = measure_eps_gen_now(agent, env, true_mean, seed=args.seed + step)
            eps_gen_hi, gen_mean_hi = measure_eps_gen_now(
                agent, env, true_mean, seed=args.seed + step, ode_steps=hi_steps)
            log["steps"].append(step)
            log["eps_gen"].append(eps_gen)
            log["eps_gen_pct"].append(100 * eps_gen / true_mean)
            log["gen_mean"].append(gen_mean)
            log["eps_gen_hi"].append(eps_gen_hi)
            log["eps_gen_hi_pct"].append(100 * eps_gen_hi / true_mean)
            log["gen_mean_hi"].append(gen_mean_hi)
            print(f"[step {step:>6}] eps_gen={eps_gen:+.4f} ({100*eps_gen/true_mean:+.2f}%)  "
                  f"eps_gen_hi(x10 steps)={eps_gen_hi:+.4f} ({100*eps_gen_hi/true_mean:+.2f}%)  "
                  f"({_time.time()-t0:.0f}s elapsed)", flush=True)
            with open(out_path, "w") as f:
                json.dump(log, f, indent=2)
        if step < args.steps:
            agent.train_step()

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
