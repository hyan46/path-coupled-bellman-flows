# fourrooms_six_method_comparison.py
"""Same 6-method comparison as discrete_mc_five_method_comparison.py (+
standard tabular TD(0)), rerun on dsf-transform's FourRooms successor-feature
MRP instead of discrete_mc: 1040 (x,y,dir) states, ergodic (no absorption),
scalar reward = room-1 indicator, evaluated from a state in room 0 (a
genuinely different room, so the return reflects the random walk's actual
room-visitation dynamics, not a near-constant).

See gym_environments/fourrooms_mrp_env.py for the env (built offline from
dsf-transform's own build_fourrooms_mrp(), no minigrid/gymnasium dependency
at runtime beyond gymnasium's Env/spaces base classes, which this project's
own discrete_mc_env.py already depends on).

Methods:
  rho0        CC-SW           create_with_kappa_rho(kappa=1.0, rho=0.0, query="retimed")
  pcbf        PCBF            create_with_kappa_rho(kappa=1.0, rho=1.0, query="same_time")
  real_bcfm   real BCFM       create_with_kappa_rho(kappa=0.0, rho=1.0, query="same_time")
  value_flow  Value Flow      JaxValueFlowRL.create(..., lambda_param=None) -- pure L_DCFM
  floq        scalar TD(0)    neural scalar critic (FQL-style), target network, batched
  standard_td tabular TD(0)   NO neural network -- literal V[s] array, constant step size
                               (alpha=0.05; see standard_td_tabular.py's docstring for why
                               NOT 1/N(s) -- that gave a spurious ~-88% "bias" on discrete_mc
                               that was a convergence-rate artifact, not a real effect)

Usage:
    python fourrooms_six_method_comparison.py --gamma 0.95 --seed 0 --steps 50000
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
from gym_environments.fourrooms_mrp_env import FourRoomsMRPEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from agent.jax_value_flow_agent import JaxValueFlowRL
from jax_evaluation import get_learned_distribution_flow

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required")

METHOD_KWARGS_CCSW = {
    "rho0": dict(kappa=1.0, noise_correlation=0.0, query="retimed"),
    "pcbf": dict(kappa=1.0, noise_correlation=1.0, query="same_time"),
    "real_bcfm": dict(kappa=0.0, noise_correlation=1.0, query="same_time"),
}
ALL_METHODS = ["rho0", "pcbf", "real_bcfm", "value_flow", "floq", "standard_td"]


class ScalarV(nn.Module):
    n_states: int
    hidden: int = 128

    @nn.compact
    def __call__(self, s):
        h = nn.Embed(num_embeddings=self.n_states, features=16)(s)
        h = nn.relu(nn.Dense(self.hidden)(h))
        h = nn.relu(nn.Dense(self.hidden)(h))
        return nn.Dense(1)(h).squeeze(-1)


def collect_batch_td0(env, batch_size):
    states, rewards, next_states, dones = [], [], [], []
    for _ in range(batch_size):
        s, _ = env.reset()
        next_obs, r, terminated, truncated, _ = env.step(0)
        states.append(int(s))
        rewards.append(float(r))
        next_states.append(int(next_obs))
        dones.append(float(terminated or truncated))
    return (np.array(states, dtype=np.int32), np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.int32), np.array(dones, dtype=np.float32))


def train_floq(env, gamma, seed, steps, n_states, batch_size=512, tau=0.005):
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

    for step in range(steps):
        states, rewards, next_states, dones = collect_batch_td0(env, batch_size)
        loss, grads = grad_fn(params, target_params, jnp.asarray(states),
                               jnp.asarray(rewards), jnp.asarray(next_states),
                               jnp.asarray(dones))
        updates, opt_state = tx.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        target_params = jax.tree_util.tree_map(
            lambda a, b: (1 - tau) * a + tau * b, target_params, params)

    v_final = float(model.apply({"params": params}, jnp.array([env.eval_state]))[0])
    return v_final


def train_standard_td(env, gamma, seed, steps, n_states, alpha=0.05):
    """Tabular TD(0), constant step size -- see standard_td_tabular.py's
    docstring for why NOT 1/N(s)."""
    rng = np.random.default_rng(seed)
    V = np.zeros(n_states, dtype=np.float64)
    obs, _ = env.reset(seed=seed, options={"start_state": env.eval_state})
    s = int(obs)
    for _ in range(steps):
        next_obs, r, terminated, truncated, _ = env.step(0)
        done = terminated or truncated
        s_next = int(next_obs) if not done else s
        td_target = r + gamma * (0.0 if done else V[s_next])
        V[s] += alpha * (td_target - V[s])
        if done:
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31)))
            s = int(obs)
        else:
            s = s_next
    return float(V[env.eval_state])


def run_method(method, env, gamma, seed, steps, n_states, n_eval_samples=4000):
    if method in METHOD_KWARGS_CCSW:
        agent = JaxCCSWFlowRL.create_with_kappa_rho(
            env=env, batch_size=512, gamma=gamma, seed=seed, **METHOD_KWARGS_CCSW[method])
        for _ in range(steps):
            agent.train_step()
        return np.asarray(get_learned_distribution_flow(agent, state=env.eval_state, n_samples=n_eval_samples))
    elif method == "value_flow":
        agent = JaxValueFlowRL.create(env=env, batch_size=512, gamma=gamma, seed=seed, lambda_param=None)
        for _ in range(steps):
            agent.train_step()
        return np.asarray(get_learned_distribution_flow(agent, state=env.eval_state, n_samples=n_eval_samples))
    elif method == "floq":
        v = train_floq(env, gamma, seed, steps, n_states)
        return np.full(n_eval_samples, v, dtype=np.float64)
    elif method == "standard_td":
        # tabular TD(0) benefits from more steps at constant, cheap cost -- run
        # 4x the neural-method step budget (still fast: no NN, no GPU needed
        # for correctness, though it runs on whatever device is present here)
        v = train_standard_td(env, gamma, seed, steps * 4, n_states)
        return np.full(n_eval_samples, v, dtype=np.float64)
    else:
        raise ValueError(method)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    p.add_argument("--out_path", type=str, default="results/fourrooms_six_method_20260917.json")
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = FourRoomsMRPEnv(gamma=args.gamma)
    n_states = env.n
    true_mean_exact = env.exact_mean()
    true_returns = env.rollout_returns(20000, seed=args.seed)
    true_mean_mc = float(true_returns.mean())
    true_std = float(true_returns.std())
    print(f"=== FourRooms gamma={args.gamma} n_states={n_states} eval_state={env.eval_state} "
          f"exact_mean={true_mean_exact:.4f} mc_mean={true_mean_mc:.4f} std={true_std:.4f} ===", flush=True)

    results = {"gamma": args.gamma, "n_states": n_states, "eval_state": env.eval_state,
               "true_mean_exact": true_mean_exact, "true_mean_mc": true_mean_mc,
               "true_std": true_std, "true_samples_head": true_returns[:400].tolist(), "runs": {}}

    for method in args.methods:
        t0 = _time.time()
        np.random.seed(args.seed)
        learned = run_method(method, env, args.gamma, args.seed, args.steps, n_states)
        lmean, lstd = float(learned.mean()), float(learned.std())
        bias_pct = 100 * (lmean - true_mean_exact) / true_mean_exact
        w1 = float(wasserstein_distance(learned, true_returns))
        print(f"[{method}] mean={lmean:.4f} std={lstd:.4f} bias={bias_pct:+.2f}% "
              f"w1={w1:.4f} ({_time.time()-t0:.0f}s)", flush=True)
        results["runs"][method] = {
            "learned_mean": lmean, "learned_std": lstd, "bias_pct": bias_pct,
            "w1": w1, "learned_samples": learned.tolist(),
        }
        with open(out_path, "w") as f:
            json.dump(results, f)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
