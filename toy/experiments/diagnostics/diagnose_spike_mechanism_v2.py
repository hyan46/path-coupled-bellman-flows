# diagnose_spike_mechanism_v2.py
"""Passive, in-graph instrumentation of rho0 (retimed, kappa=1, rho=0)
training to 1,000,000 steps -- fixes the two flaws in
diagnose_spike_mechanism.py's first attempt:

  1. That version probed x_prime via a SEPARATE side-batch, calling
     env.reset() ~512 extra times every 1000 steps -- this consumes
     additional draws from the same shared np.random/env RNG stream the
     real training loop uses, so even "the same seed" diverges from an
     uninstrumented run almost immediately. Ran the full 400k steps here
     and caught nothing, right through the region (step 360k) where the
     original run spiked -- inconclusive, not a real negative result.
  2. That version saved no agent state, so even if it HAD caught a spike,
     there would be no way to rewind and replay it with finer instrumentation.

This version computes ALL diagnostics (max|x_prime|, min(alpha), max|q_x|,
max|D|, max|C|) as EXTRA OUTPUTS of the SAME jitted train step that
actually trains the model -- same batch, same rng draws, zero extra RNG
consumption, so the training trajectory is bit-for-bit what an
uninstrumented run would produce. It also saves real agent state
(flax serialization) every CKPT_EVERY steps, so if a spike is caught, the
run can be resumed from shortly beforehand for closer inspection.

This is a standalone reimplementation of JaxCCSWFlowRL's retimed
train_step_jit (agent/jax_agent_ccsw.py, query="retimed" branch) with
diagnostic aux outputs added -- not a call into the shared module's own
_make_train_step, which returns only the loss.

Usage:
    python diagnose_spike_mechanism_v2.py --gamma 0.995 --seed 0 --steps 1000000 --log_every 5000
"""
import argparse
import json
import sys
import time as _time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from flax import serialization

sys.path.insert(0, ".")
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_models import ode_solve
from jax_evaluation import get_learned_distribution_flow

EVAL_STATE = 10
KMAX_CORRECTED = 6000
ALPHA_EPS = 1e-6
EPS_T = 1e-4
CKPT_EVERY = 10000


def corrected_sampler(env, gamma, n_samples, seed, start_state=EVAL_STATE):
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[start_state]
    return rng.choice(atoms, size=n_samples, p=w / w.sum())


def make_instrumented_train_step(agent):
    """Standalone copy of JaxCCSWFlowRL's retimed train_step_jit
    (kappa=1, rho=0, coupling='indep') with diagnostic aux outputs added."""
    gamma = agent.gamma
    tau_polyak = agent.tau
    model = agent.model
    ode_steps = agent.train_ode_steps
    kappa = float(agent.kappa)
    rho = float(agent.noise_correlation)

    @jax.jit
    def train_step_jit(state, batch, rng):
        rng, t_rng, path_rng, aux_rng = jax.random.split(rng, 4)
        B = batch["states"].shape[0]
        states = batch["states"]
        rewards = batch["rewards"].reshape(B, 1)
        next_states = batch["next_states"]
        dones = batch["dones"].reshape(B, 1)
        terminal_current = batch.get("terminal_current", jnp.zeros((B, 1))).reshape(B, 1)

        t = jax.random.uniform(t_rng, (B, 1))
        eps_path = jax.random.normal(path_rng, (B, 1))
        eps_aux = jax.random.normal(aux_rng, (B, 1))
        eps_succ = rho * eps_path + jnp.sqrt(max(1.0 - rho ** 2, 0.0)) * eps_aux

        gamma_mask = gamma * (1.0 - dones)
        x_prime = ode_solve(model.apply, state.target_params, eps_succ,
                             s=next_states, a=None, steps=ode_steps)
        if x_prime.ndim == 1:
            x_prime = x_prime[:, None]
        x_prime = jnp.where(dones, 0.0, x_prime)

        z_t = (1.0 - t) * eps_path + t * (rewards + gamma_mask * x_prime)
        C = x_prime - eps_path
        u_samp = rewards + gamma_mask * x_prime - eps_path

        alpha = jnp.maximum(1.0 - (1.0 - gamma_mask) * t, ALPHA_EPS)
        q_t = jnp.clip(gamma_mask * t / alpha, EPS_T, 1.0 - EPS_T)
        q_x = (z_t - t * rewards) / alpha
        g = gamma_mask / alpha

        D = model.apply({"params": state.target_params}, q_x, q_t, next_states, None)
        if D.ndim == 1:
            D = D[:, None]
        D = jnp.where(dones, -eps_path, D)

        v_target = u_samp + kappa * g * (D - C)
        v_target = jnp.where(terminal_current, -eps_path, v_target)

        def loss_fn(params):
            v_pred = model.apply({"params": params}, z_t, t, states, None)
            if v_pred.ndim == 1:
                v_pred = v_pred[:, None]
            return jnp.mean((v_pred - v_target) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        new_state = state.apply_gradients(grads=grads)
        new_target = jax.tree_util.tree_map(
            lambda p, tp: tau_polyak * p + (1.0 - tau_polyak) * tp,
            new_state.params, state.target_params)
        new_state = new_state.replace(target_params=new_target)

        aux = {
            "max_abs_x_prime": jnp.max(jnp.abs(x_prime)),
            "min_alpha": jnp.min(alpha),
            "max_abs_q_x": jnp.max(jnp.abs(q_x)),
            "max_abs_D": jnp.max(jnp.abs(D)),
            "max_abs_C": jnp.max(jnp.abs(C)),
            "max_abs_v_target": jnp.max(jnp.abs(v_target)),
        }
        return new_state, rng, loss, aux

    return train_step_jit


def save_state(agent, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(serialization.to_bytes(agent.state))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--log_every", type=int, default=5000)
    p.add_argument("--ckpt_dir", type=str, default="results/diagnose_v2_agent_ckpts")
    p.add_argument("--out_path", type=str, default="results/diagnose_spike_v2_20260917.json")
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
    train_step_jit = make_instrumented_train_step(agent)

    log = []
    window_max = {k: 0.0 for k in ["max_abs_x_prime", "max_abs_q_x", "max_abs_D",
                                     "max_abs_C", "max_abs_v_target"]}
    window_min_alpha = 1.0
    window_max_loss = 0.0

    t0 = _time.time()
    for step in range(args.steps):
        batch_np = agent._sample_batch()
        batch = {k: jnp.array(v) for k, v in batch_np.items()}
        agent.state, agent.rng, loss, aux = train_step_jit(agent.state, batch, agent.rng)
        loss_f = float(loss)
        window_max_loss = max(window_max_loss, loss_f)
        window_min_alpha = min(window_min_alpha, float(aux["min_alpha"]))
        for k in window_max:
            window_max[k] = max(window_max[k], float(aux[k]))

        if step % CKPT_EVERY == 0:
            save_state(agent, Path(args.ckpt_dir) / f"step_{step}.msgpack")
            print(f"  [saved agent state at step {step}]", flush=True)

        if args.log_every and step % args.log_every == 0:
            l = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=500)
            bias_pct = 100 * (float(np.mean(l)) - true_mean) / true_mean
            entry = {"step": step, "bias_pct": bias_pct, "loss": loss_f,
                      "window_max_loss": window_max_loss, "window_min_alpha": window_min_alpha,
                      **{k: v for k, v in window_max.items()}}
            log.append(entry)
            print(f"step={step:>8} bias={bias_pct:+7.2f}% loss={loss_f:.4f} "
                  f"win_max_loss={window_max_loss:.2f} win_min_alpha={window_min_alpha:.3e} "
                  f"win_max|x_prime|={window_max['max_abs_x_prime']:.2f} "
                  f"win_max|q_x|={window_max['max_abs_q_x']:.2f} "
                  f"win_max|D|={window_max['max_abs_D']:.2f} "
                  f"win_max|C|={window_max['max_abs_C']:.2f} "
                  f"win_max|v_target|={window_max['max_abs_v_target']:.2f}", flush=True)
            window_max = {k: 0.0 for k in window_max}
            window_min_alpha = 1.0
            window_max_loss = 0.0
            with open(out_path, "w") as f:
                json.dump({"gamma": args.gamma, "true_mean": true_mean, "log": log}, f)

    save_state(agent, Path(args.ckpt_dir) / f"step_{args.steps}_final.msgpack")
    print(f"wrote {out_path} ({_time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
