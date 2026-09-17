# scalar_td0_baseline.py
"""Plain scalar TD(0) baseline -- FQL's critic architecture (a simple MLP
regressing to a scalar V/Q via ordinary TD(0), no distributional
representation, no flow-matching at all) -- to directly test whether the
mean bias found today is specific to distributional/flow-matching
learning, or a generic property of ANY neural-network TD(0) bootstrap.

NAMING NOTE, flagged 2026-09-17: this script (and its "floq" method-key
label in downstream scripts: discrete_mc_five_method_comparison.py,
discrete_mc_long_horizon_convergence.py, fourrooms_six_method_comparison.py,
kappa_ode_steps_tradeoff.py) is NOT the real FloQ (Training Critics via
Flow-Matching, ICLR 2026). Real FloQ models the Q/V-function itself as a
velocity field over a scalar latent, trained with a linear flow-matching
loss against a scalar TD-bootstrapped target, with HL-Gauss input encoding
and Fourier time embedding -- see real_floq.py for the correct
implementation. This script is the ORIGINAL, correctly-scoped "plain
scalar TD(0)" control it was always meant to be; the "floq" nickname
attached to it later in the session was the naming error, not this file's
actual content. Not renaming the downstream "floq" method-key mid-flight
(same policy as bcfm_no_bootstrap.py's naming-error note) -- treat every
"floq" label elsewhere in this project's scripts/results as THIS plain
scalar-TD(0) baseline, not the paper's method, until a proper rename lands.

Trains on REAL environment transitions (env.step()), exactly like the
flow-matching methods -- no oracle involved in training at all, only in
the final evaluation reference (using the CORRECTED oracles established
today: exact geometric formula for solitaire, _exact_law(gamma,
kmax=6000) for discrete_mc).

Usage:
    python scalar_td0_baseline.py --env solitaire --seed 0 --steps 50000
    python scalar_td0_baseline.py --env discrete_mc --gamma 0.995 --seed 0 --steps 50000
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from flax import linen as nn
import optax

sys.path.insert(0, ".")
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.discrete_mc_env import DiscreteMCEnv

EVAL_STATE_DMC = 10
KMAX_CORRECTED = 6000


class ScalarV(nn.Module):
    n_states: int
    hidden: int = 128

    @nn.compact
    def __call__(self, s):
        if self.n_states > 1:
            h = nn.Embed(num_embeddings=self.n_states, features=16)(s)
        else:
            h = jnp.zeros((s.shape[0], 1))
        h = nn.relu(nn.Dense(self.hidden)(h))
        h = nn.relu(nn.Dense(self.hidden)(h))
        v = nn.Dense(1)(h)
        return v.squeeze(-1)


def collect_batch(env, batch_size, n_states, rng_np):
    """Real environment transitions, matching the flow-matching agents' own
    data collection (fresh transitions each step, not a replay buffer)."""
    states, rewards, next_states, dones = [], [], [], []
    for _ in range(batch_size):
        s = env.state if n_states > 1 else 0
        obs, r, terminated, truncated, info = env.step(0)
        states.append(s)
        rewards.append(r)
        next_states.append(obs if not (terminated or truncated) else 0)
        dones.append(float(terminated or truncated))
        if terminated or truncated:
            if n_states > 1:
                env.reset(options={"start_state": EVAL_STATE_DMC})
            else:
                env.reset(seed=int(rng_np.integers(0, 2**31)))
    return (np.array(states), np.array(rewards, dtype=np.float32),
            np.array(next_states), np.array(dones, dtype=np.float32))


def true_mean_solitaire():
    gamma, p_fail = 0.9, 1 / 6
    return (5 / 6) / (1 - (5 / 6) * gamma)


def true_mean_discrete_mc(gamma, state=EVAL_STATE_DMC):
    env = DiscreteMCEnv(n=20)
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    w = p[state]
    return float((atoms * w).sum() / w.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["solitaire", "discrete_mc"], required=True)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--out_path", type=str, default=None)
    args = p.parse_args()

    if args.env == "solitaire":
        gamma = args.gamma or 0.9
        env = SolitaireDiceEnv(gamma=gamma)
        env.reset(seed=args.seed)
        n_states = 1
        true_mean = true_mean_solitaire()
        eval_state = 0
    else:
        gamma = args.gamma or 0.95
        env = DiscreteMCEnv(n=20)
        env.reset(options={"start_state": EVAL_STATE_DMC})
        n_states = 20
        true_mean = true_mean_discrete_mc(gamma)
        eval_state = EVAL_STATE_DMC

    out_path = Path(args.out_path or f"results/scalar_td0_{args.env}_g{gamma}_20260916.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"env={args.env} gamma={gamma} true_mean={true_mean:.4f}", flush=True)

    rng_np = np.random.default_rng(args.seed)
    model = ScalarV(n_states=n_states)
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    s0 = jnp.zeros((1,), dtype=jnp.int32)
    params = model.init(init_rng, s0)["params"]
    target_params = params
    tx = optax.adam(5e-3)
    opt_state = tx.init(params)

    def loss_fn(params, target_params, states, rewards, next_states, dones):
        v_next = model.apply({"params": target_params}, next_states)
        target = rewards + gamma * (1 - dones) * jax.lax.stop_gradient(v_next)
        v_pred = model.apply({"params": params}, states)
        return jnp.mean((v_pred - jax.lax.stop_gradient(target)) ** 2)

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    t0 = _time.time()
    for step in range(args.steps):
        states, rewards, next_states, dones = collect_batch(env, args.batch_size, n_states, rng_np)
        states_j = jnp.asarray(states, dtype=jnp.int32)
        next_states_j = jnp.asarray(next_states, dtype=jnp.int32)
        rewards_j = jnp.asarray(rewards)
        dones_j = jnp.asarray(dones)
        loss, grads = grad_fn(params, target_params, states_j, rewards_j, next_states_j, dones_j)
        updates, opt_state = tx.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        target_params = jax.tree_util.tree_map(
            lambda a, b: (1 - args.tau) * a + args.tau * b, target_params, params)
        if step % 5000 == 0:
            v_eval = float(model.apply({"params": params}, jnp.array([eval_state]))[0])
            bias_pct = 100 * (v_eval - true_mean) / true_mean
            print(f"[step {step:>6}] V={v_eval:.4f} bias={bias_pct:+.2f}% ({_time.time()-t0:.0f}s)", flush=True)

    v_final = float(model.apply({"params": params}, jnp.array([eval_state]))[0])
    bias_pct = 100 * (v_final - true_mean) / true_mean
    print(f"FINAL: V={v_final:.4f} true_mean={true_mean:.4f} bias={bias_pct:+.2f}%", flush=True)

    with open(out_path, "w") as f:
        json.dump({"env": args.env, "gamma": gamma, "true_mean": true_mean,
                    "learned_V": v_final, "bias_pct": bias_pct}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
