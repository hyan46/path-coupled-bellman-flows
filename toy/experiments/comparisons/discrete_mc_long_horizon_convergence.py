# discrete_mc_long_horizon_convergence.py
"""Long-horizon bias-vs-steps convergence trace for rho0/rho1/pcbf/real_bcfm/
floq on discrete_mc at gamma=0.995, out to 1,000,000 steps (20x today's
standard 50k budget), checkpointed every 25,000 steps.

Motivation: the D0 diagnostic (50k steps, checkpointed every 2000) showed
bias for rho0/rho1/pcbf still declining steeply at step 48,000 with no
plateau -- so today's 50k-step "final" numbers are snapshots of a shared
transient, not converged fixed points. Correctly-tuned tabular TD(0) on
this same 20-state chain at gamma=0.995 needed ~2M steps (constant
alpha=0.05) to actually converge (bias -10.02% at 50k -> -0.16% at 2M).
This script checks whether the neural/flow-matching methods show the same
kind of eventual flattening, and at what step count, rather than assuming
a step budget in advance.

value_flow is EXCLUDED: it diverges (confirmed 5/5 seeds, chaotic sign),
not slow-converges -- more steps make divergence worse, not better.

Checkpoints incrementally: the on-disk JSON is rewritten after every
log_every-step checkpoint, not just at the end of a method's training, so a
kill mid-run preserves the full bias-vs-steps curve up to that point for
analysis. NOTE this does NOT resume actual training state -- re-running an
interrupted method restarts that method's training from step 0 (agent
params aren't serialized); only already-`done` methods are skipped on
resume. The guarantee is "don't lose the curve data," not "resume exactly
where training stopped."

Usage:
    python discrete_mc_long_horizon_convergence.py --gamma 0.995 --seed 0 --steps 1000000 --log_every 25000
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
sys.path.insert(0, "experiments/baselines")
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_learned_distribution_flow
from real_bcfm import EVAL_STATE_DMC as EVAL_STATE  # 10 -- keep single source of truth

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required")

KMAX_CORRECTED = 6000
METHOD_KWARGS_CCSW = {
    "rho0": dict(kappa=1.0, noise_correlation=0.0, query="retimed"),
    "rho1": dict(kappa=1.0, noise_correlation=1.0, query="retimed"),
    "pcbf": dict(kappa=1.0, noise_correlation=1.0, query="same_time"),
    "real_bcfm": dict(kappa=0.0, noise_correlation=1.0, query="same_time"),
}


def corrected_sampler(env, gamma, n_samples, seed, start_state=EVAL_STATE):
    atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
    rng = np.random.default_rng(seed)
    w = p[start_state]
    return rng.choice(atoms, size=n_samples, p=w / w.sum())


def collect_batch_td0(env, batch_size):
    states, rewards, next_states, dones = [], [], [], []
    for _ in range(batch_size):
        s, _ = env.reset()
        next_obs, r, terminated, truncated, _ = env.step(0)
        states.append(int(s)); rewards.append(float(r))
        next_states.append(int(next_obs)); dones.append(float(terminated or truncated))
    return (np.array(states, dtype=np.int32), np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.int32), np.array(dones, dtype=np.float32))


def train_ccsw_family(env, gamma, seed, steps, kwargs, log_every, true_mean, ckpt_log, on_checkpoint):
    agent = JaxCCSWFlowRL.create_with_kappa_rho(env=env, batch_size=512, gamma=gamma, seed=seed, **kwargs)
    for step in range(steps):
        agent.train_step()
        if log_every and step % log_every == 0:
            l = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=1000)
            bias_pct = 100 * (float(np.mean(l)) - true_mean) / true_mean
            # mean training loss over the window since the last checkpoint --
            # lets us see whether the LOSS has plateaued even while bias
            # (correctness) is still drifting, or vice versa
            window = agent.total_hist[-log_every:] if log_every else agent.total_hist
            mean_loss = float(np.mean(window)) if window else float("nan")
            entry = {"step": step, "mean": float(np.mean(l)), "bias_pct": bias_pct, "loss": mean_loss}
            ckpt_log.append(entry)
            print(f"    step={step:>8} mean={np.mean(l):.3f} bias={bias_pct:+.2f}% loss={mean_loss:.5f}", flush=True)
            on_checkpoint()
    learned = get_learned_distribution_flow(agent, state=EVAL_STATE, n_samples=4000)
    return np.asarray(learned)


def train_floq(env, gamma, seed, steps, log_every, true_mean, ckpt_log, on_checkpoint,
               n_states=20, batch_size=512, tau=0.005):
    from flax import linen as nn
    import optax

    class ScalarV(nn.Module):
        n_states: int
        hidden: int = 128
        @nn.compact
        def __call__(self, s):
            h = nn.Embed(num_embeddings=self.n_states, features=16)(s)
            h = nn.relu(nn.Dense(self.hidden)(h))
            h = nn.relu(nn.Dense(self.hidden)(h))
            return nn.Dense(1)(h).squeeze(-1)

    model = ScalarV(n_states=n_states)
    rng = jax.random.PRNGKey(seed)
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
    loss_window = []

    for step in range(steps):
        states, rewards, next_states, dones = collect_batch_td0(env, batch_size)
        loss, grads = grad_fn(params, target_params, jnp.asarray(states), jnp.asarray(rewards),
                               jnp.asarray(next_states), jnp.asarray(dones))
        updates, opt_state = tx.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        target_params = jax.tree_util.tree_map(lambda a, b: (1 - tau) * a + tau * b, target_params, params)
        loss_window.append(float(loss))
        if log_every and step % log_every == 0:
            v = float(model.apply({"params": params}, jnp.array([EVAL_STATE]))[0])
            bias_pct = 100 * (v - true_mean) / true_mean
            mean_loss = float(np.mean(loss_window))
            ckpt_log.append({"step": step, "mean": v, "bias_pct": bias_pct, "loss": mean_loss})
            print(f"    step={step:>8} mean={v:.3f} bias={bias_pct:+.2f}% loss={mean_loss:.5f}", flush=True)
            loss_window = []
            on_checkpoint()

    v_final = float(model.apply({"params": params}, jnp.array([EVAL_STATE]))[0])
    return np.full(4000, v_final, dtype=np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--log_every", type=int, default=20000)
    p.add_argument("--methods", nargs="+", default=["rho0", "rho1", "pcbf", "real_bcfm", "floq"])
    p.add_argument("--out_path", type=str, default="results/discrete_mc_long_horizon_20260917.json")
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)

    env = DiscreteMCEnv(n=20)
    env.reset(seed=args.seed)
    true_returns = corrected_sampler(env, args.gamma, 20000, seed=args.seed)
    true_mean = float(np.mean(true_returns))
    true_std = float(np.std(true_returns))
    print(f"=== gamma={args.gamma} oracle mean={true_mean:.4f} std={true_std:.4f} steps={args.steps} ===", flush=True)

    results.setdefault("meta", {"gamma": args.gamma, "true_mean": true_mean, "true_std": true_std,
                                  "steps": args.steps, "log_every": args.log_every})
    results.setdefault("runs", {})

    for method in args.methods:
        if method in results["runs"] and results["runs"][method].get("done"):
            print(f"[{method}] already done, skipping", flush=True)
            continue
        t0 = _time.time()
        np.random.seed(args.seed)
        env.reset(seed=args.seed)
        ckpt_log = []
        results["runs"][method] = {"ckpt_log": ckpt_log, "done": False}

        def on_checkpoint():
            # write-through after EVERY checkpoint, not just at method end --
            # a kill mid-training loses at most one log_every chunk, not the
            # whole method's progress on a run that can take hours.
            with open(out_path, "w") as f:
                json.dump(results, f)

        print(f"[{method}] starting {args.steps} steps...", flush=True)
        if method == "floq":
            learned = train_floq(env, args.gamma, args.seed, args.steps, args.log_every, true_mean,
                                  ckpt_log, on_checkpoint)
        else:
            learned = train_ccsw_family(env, args.gamma, args.seed, args.steps,
                                         METHOD_KWARGS_CCSW[method], args.log_every, true_mean,
                                         ckpt_log, on_checkpoint)
        lmean, lstd = float(learned.mean()), float(learned.std())
        bias_pct = 100 * (lmean - true_mean) / true_mean
        w1 = float(wasserstein_distance(learned, true_returns))
        print(f"[{method}] FINAL mean={lmean:.4f} bias={bias_pct:+.2f}% w1={w1:.4f} "
              f"({_time.time()-t0:.0f}s)", flush=True)
        results["runs"][method] = {
            "learned_mean": lmean, "learned_std": lstd, "bias_pct": bias_pct,
            "w1": w1, "ckpt_log": ckpt_log, "done": True,
        }
        with open(out_path, "w") as f:
            json.dump(results, f)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
