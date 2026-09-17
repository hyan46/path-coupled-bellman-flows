# diagnose_spike_mechanism.py
"""Live instrumentation of a real rho0 (retimed, kappa=1, rho=0) training
run: periodically recompute x_prime (the target network's own ODE-generated
successor sample) on a fresh batch using the agent's CURRENT target_params,
and log its magnitude alongside the checkpoint bias/loss -- to directly test
whether spikes in x_prime magnitude precede/coincide with the catastrophic
loss spikes seen in the long-horizon runs (the alpha-division hypothesis was
checked algebraically and REFUTED -- see conversation -- this checks the
next most likely candidate: an occasional extreme x_prime from the ODE
integrator itself, not the retimed query's alpha term).

Does NOT modify the shared agent module -- calls ode_solve() directly on a
side batch using the agent's live target_params, same construction as
_make_train_step's own x_prime computation.

Usage:
    python diagnose_spike_mechanism.py --gamma 0.995 --seed 0 --steps 200000 --log_every 1000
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
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_models import ode_solve
from jax_evaluation import get_learned_distribution_flow

EVAL_STATE = 10
KMAX_CORRECTED = 6000


def corrected_sampler(env, gamma, n_samples, seed, start_state=EVAL_STATE):
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[start_state]
    return rng.choice(atoms, size=n_samples, p=w / w.sum())


def probe_x_prime(agent, probe_batch_size=512, probe_seed=0):
    """Recompute x_prime on a fresh probe batch using the agent's CURRENT
    target_params -- same construction _make_train_step uses internally."""
    states, next_states, dones = [], [], []
    for _ in range(probe_batch_size):
        s, _ = agent.env.reset()
        next_obs, r, terminated, truncated, _ = agent.env.step(0)
        next_states.append(int(next_obs))
        dones.append(1.0 if (terminated or truncated) else 0.0)
    next_states = jnp.array(next_states, dtype=jnp.int32)
    dones = jnp.array(dones).reshape(-1, 1)

    rng = jax.random.PRNGKey(probe_seed)
    eps_succ = jax.random.normal(rng, (probe_batch_size, 1))
    x_prime = ode_solve(agent.model.apply, agent.state.target_params, eps_succ,
                         s=next_states, a=None, steps=agent.train_ode_steps)
    x_prime = jnp.where(dones, 0.0, x_prime)
    x_prime_np = np.asarray(x_prime)
    return {
        "max_abs": float(np.abs(x_prime_np).max()),
        "mean_abs": float(np.abs(x_prime_np).mean()),
        "p99_abs": float(np.percentile(np.abs(x_prime_np), 99)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--out_path", type=str, default="results/diagnose_spike_20260917.json")
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = DiscreteMCEnv(n=20)
    env.reset(seed=args.seed)
    true_returns = corrected_sampler(env, args.gamma, 20000, seed=args.seed)
    true_mean = float(np.mean(true_returns))
    print(f"=== gamma={args.gamma} oracle mean={true_mean:.4f} ===", flush=True)

    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=args.gamma, seed=args.seed,
        kappa=1.0, noise_correlation=0.0, query="retimed")

    log = []
    max_loss_seen = 0.0
    for step in range(args.steps):
        loss = agent.train_step()
        max_loss_seen = max(max_loss_seen, loss)
        if step % args.log_every == 0:
            xp_stats = probe_x_prime(agent, probe_seed=step)
            l = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=500)
            bias_pct = 100 * (float(np.mean(l)) - true_mean) / true_mean
            entry = {"step": step, "bias_pct": bias_pct, "loss": loss,
                     "max_loss_since_last": max_loss_seen, **xp_stats}
            log.append(entry)
            print(f"step={step:>8} bias={bias_pct:+7.2f}% loss={loss:.4f} "
                  f"max_loss_window={max_loss_seen:.2f} x_prime[max={xp_stats['max_abs']:.2f} "
                  f"mean={xp_stats['mean_abs']:.2f} p99={xp_stats['p99_abs']:.2f}]", flush=True)
            max_loss_seen = 0.0
            with open(out_path, "w") as f:
                json.dump({"gamma": args.gamma, "true_mean": true_mean, "log": log}, f)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
