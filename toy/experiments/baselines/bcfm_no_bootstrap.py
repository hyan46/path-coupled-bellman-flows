# bcfm_no_bootstrap.py
"""NAMING ERROR, flagged 2026-09-17, EVT-20260917-559203: everything this
file calls "BCFM" is NOT the actual BCFM from the Value Flows paper
(ICLR 2026, Eq 17-18, "Bootstrapped Conditional Flow Matching"). Real BCFM
IS bootstrapped and rho=1-coupled -- see real_bcfm.py for the correct
implementation (create_with_kappa_rho(kappa=0.0, noise_correlation=1.0,
query="same_time"), no new agent code needed at all). This file's
diagnostic (direct oracle-sample fitting, no bootstrap whatsoever) is
still a legitimate, useful control -- it should just never have been
named "BCFM". Not renamed yet (multiple downstream scripts reference this
file's "bcfm" method key; renaming mid-flight risked breaking in-progress
jobs) -- treat every "bcfm"/"BCFM" label in THIS file and its callers as
this oracle-direct-fit diagnostic, not the paper's method, until a proper
rename lands.

Original (now-corrected-in-meaning-only) docstring below:

BCFM baseline: plain (behavior-cloning) flow matching fit DIRECTLY to
real return samples -- NO recursive velocity bootstrapping, no target
network, no self-referential training signal of any kind.

Training data is drawn i.i.d. from the environment's own exact theoretical
return law (sample_theoretical_distribution) at the fixed eval state, so
this is the best-case, ceiling baseline: if the network can't recover the
true dispersion even here, the limitation is architecture/capacity, not
bootstrapping. If it DOES recover the true dispersion cleanly (expected),
that confirms the collapse mechanism (Theorems 8-10) is specific to
recursive bootstrapping and not an inherent flow-matching limitation.

Uses the exact same Velocity network and ode_solve as the CC-SW/PCBF
agents (jax_models.py) so it's an apples-to-apples architecture comparison
-- only the training signal changes (real samples vs. bootstrapped x').

Usage:
    python bcfm_no_bootstrap.py --envs bernoulli solitaire discrete_mc --seed 0 --steps 50000
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax

sys.path.insert(0, ".")
from jax_models import Velocity, ode_solve
from gym_environments.single_state_bernoulli_env import SingleStateBernoulliEnv
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.discrete_mc_env import DiscreteMCEnv

ENVS = {
    "bernoulli": (lambda: SingleStateBernoulliEnv(gamma=0.5), 0.5, 0, 5000, False),
    "solitaire": (lambda: SolitaireDiceEnv(gamma=0.9), 0.9, 0, 5000, False),
    "discrete_mc": (lambda: DiscreteMCEnv(n=20), 0.95, 10, 20000, True),
}


def make_true_sampler(env, gt_samples, needs_start_state, eval_state, gamma):
    if needs_start_state:
        def sampler(n, seed):
            return env.sample_theoretical_distribution(
                n_samples=n, gamma=gamma, start_state=eval_state, seed=seed)
    else:
        def sampler(n, seed):
            return env.sample_theoretical_distribution(n_samples=n)
    return sampler


def train_bcfm(env_name, seed, steps, batch_size=512, n_eval_samples=4000):
    make_env, gamma, eval_state, gt_samples, needs_start_state = ENVS[env_name]
    env = make_env()
    env.reset(seed=seed)
    sampler = make_true_sampler(env, gt_samples, needs_start_state, eval_state, gamma)

    model = Velocity(n_states=1, n_actions=1, hidden=256, emb_dim=16)
    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)
    x0 = jnp.zeros((1, 1)); t0 = jnp.zeros((1, 1)); s0 = jnp.zeros((1,), dtype=jnp.int32)
    params = model.init(init_rng, x0, t0, s0)["params"]
    tx = optax.adam(5e-3)
    opt_state = tx.init(params)

    def loss_fn(params, z_t, t, s, v_target):
        v_pred = model.apply({"params": params}, z_t, t, s)
        return jnp.mean((v_pred - v_target) ** 2)

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    for step in range(steps):
        rng, t_rng, eps_rng = jax.random.split(rng, 3)
        # real return samples, no bootstrap, no target network -- straight from
        # the environment's own exact law
        G = sampler(batch_size, seed=step)  # different draw each step, i.i.d.
        G = jnp.asarray(G, dtype=jnp.float32).reshape(-1, 1)
        eps = jax.random.normal(eps_rng, (batch_size, 1))
        t = jax.random.uniform(t_rng, (batch_size, 1))
        z_t = t * G + (1 - t) * eps
        v_target = G - eps  # rectified-flow target
        s = jnp.zeros((batch_size,), dtype=jnp.int32)
        loss, grads = grad_fn(params, z_t, t, s, v_target)
        updates, opt_state = tx.update(grads, opt_state)
        params = optax.apply_updates(params, updates)

    eps_eval = jax.random.normal(jax.random.PRNGKey(seed + 9999), (n_eval_samples, 1))
    s_eval = jnp.zeros((n_eval_samples,), dtype=jnp.int32)
    learned = ode_solve(model.apply, params, eps_eval, s=s_eval, a=None, steps=50)
    true_returns = sampler(gt_samples, seed=seed + 1)

    return np.asarray(learned).flatten(), np.asarray(true_returns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=list(ENVS.keys()), choices=list(ENVS.keys()))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--out_dir", type=str, default="results/bcfm_no_bootstrap_20260916")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for env_name in args.envs:
        t0 = _time.time()
        learned, true_returns = train_bcfm(env_name, args.seed, args.steps)
        print(f"[{env_name} bcfm] done in {_time.time()-t0:.0f}s "
              f"learned_mean={learned.mean():.4f} learned_std={learned.std():.4f} "
              f"true_mean={true_returns.mean():.4f} true_std={true_returns.std():.4f}",
              flush=True)
        with open(out_dir / f"{env_name}_bcfm.json", "w") as f:
            json.dump({"learned": learned.tolist(), "true": true_returns.tolist()}, f)
        print(f"wrote {out_dir / f'{env_name}_bcfm.json'}", flush=True)


if __name__ == "__main__":
    main()
