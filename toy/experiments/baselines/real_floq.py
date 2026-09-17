# real_floq.py
"""The ACTUAL FloQ (Training Critics via Flow-Matching, ICLR 2026,
https://proceedings.iclr.cc/paper_files/paper/2026/file/59d15ab03bd84330d44313eb203c3bb6-Paper-Conference.pdf).

NAMING NOTE: everything called "floq" earlier in this project's session was
a self-invented nickname for a plain scalar-critic TD(0) baseline -- NOT
the real FloQ method. Real FloQ models the Q-function (here: V-function,
since our toy envs are single-action / pure policy-eval, so Q(s,a)=V(s)
and FQL's actor-sampling step is a no-op) as a VELOCITY FIELD over a
SCALAR latent z, integrated via Euler's method (Eq 4.1), trained with a
linear flow-matching loss against a scalar TD-bootstrapped target
(Eq 4.2, Algorithm 1) -- this is fundamentally a MEAN-VALUE (non-
distributional) method that uses flow-matching purely as an iterative-
compute EXPRESSIVITY mechanism for a scalar critic, explicitly NOT
distributional RL (paper's own words). Two design choices the paper
calls "crucial"/"critical" (Section 4.3, ablations) are included here
rather than skipped:
  1. HL-Gauss (categorical histogram) encoding of the interpolant z(t)
     as the network's INPUT (output remains scalar).
  2. Fourier-basis embedding of t as network input.
Hyperparameters adapted from Table 6 (K=8 flow steps, m=8 target noise
samples, tau=0.005, Fourier dim=64) where they transfer directly; network
width/depth and the HL-Gauss bin range/sigma are rescaled down from the
paper's offline-RL scale ([512]*4, sigma=16 over OGBench's Q-range) to
this project's toy scale, since a 4-layer-512 MLP and sigma=16 are sized
for value ranges in the hundreds on OGBench, not a 20-state discrete_mc
chain or a single-state Bernoulli/solitaire MRP.

Usage:
    python real_floq.py --env discrete_mc --gamma 0.995 --seed 0 --steps 50000
    python real_floq.py --env solitaire --seed 0 --steps 50000
    python real_floq.py --env bernoulli --seed 0 --steps 50000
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
from gym_environments.discrete_mc_env import DiscreteMCEnv
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.single_state_bernoulli_env import SingleStateBernoulliEnv

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required")

KMAX_CORRECTED = 6000
K_FLOW_STEPS = 8          # Table 6: Critic Flow steps
M_TARGET_SAMPLES = 8      # Table 6: Number Of Initial Noise Samples
FOURIER_DIM = 64          # Table 6: Fourier Time Embed Dimension
TAU = 0.005               # Table 6: Target network smoothing coeff.
N_BINS = 101              # HL-Gauss categorical bins (toy-scale choice, paper doesn't fix this)

ENV_DEFAULTS = {
    "discrete_mc": dict(gamma=0.995, eval_state=10, n_states=20),
    "solitaire": dict(gamma=0.9, eval_state=0, n_states=1),
    "bernoulli": dict(gamma=0.5, eval_state=0, n_states=1),
}


def make_env(env_name, gamma):
    if env_name == "discrete_mc":
        return DiscreteMCEnv(n=20)
    elif env_name == "solitaire":
        return SolitaireDiceEnv(gamma=gamma)
    elif env_name == "bernoulli":
        return SingleStateBernoulliEnv(gamma=gamma)
    raise ValueError(env_name)


def true_samples_solitaire(gamma, n, seed=0):
    rng = np.random.default_rng(seed)
    p_fail = 1 / 6
    u = rng.random(n)
    k = np.floor(np.log(1 - u) / np.log(1 - p_fail)).astype(int)
    return (1 - gamma ** k) / (1 - gamma)


def oracle_samples(env_name, env, gamma, n_samples, seed, eval_state):
    if env_name == "discrete_mc":
        atoms, p, term = env._exact_law(gamma, kmax=KMAX_CORRECTED)
        rng = np.random.default_rng(seed)
        w = p[eval_state]
        return rng.choice(atoms, size=n_samples, p=w / w.sum())
    elif env_name == "solitaire":
        return true_samples_solitaire(gamma, n_samples, seed=seed)
    elif env_name == "bernoulli":
        env.reset(seed=seed)
        return env.sample_theoretical_distribution(n_samples=n_samples)
    raise ValueError(env_name)


def fourier_embed(t, dim=FOURIER_DIM):
    """Standard sinusoidal time embedding, log-spaced frequencies."""
    half = dim // 2
    freqs = jnp.exp(jnp.linspace(0, jnp.log(1000.0), half))
    args = t * freqs[None, :]
    return jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)


def hl_gauss_encode(z, bin_lo, bin_hi, sigma, n_bins=N_BINS):
    """HL-Gauss categorical encoding (Farebrother et al. 2024): PDF of
    N(z, sigma^2) integrated over n_bins histogram bins spanning
    [bin_lo, bin_hi]. z: (B,1). Returns (B, n_bins)."""
    edges = jnp.linspace(bin_lo, bin_hi, n_bins + 1)
    cdf = 0.5 * (1.0 + jax.lax.erf((edges[None, :] - z) / (sigma * jnp.sqrt(2.0))))
    probs = cdf[:, 1:] - cdf[:, :-1]
    probs = probs / jnp.clip(probs.sum(axis=-1, keepdims=True), 1e-8, None)
    return probs


class FloqVelocity(nn.Module):
    n_states: int
    bin_lo: float
    bin_hi: float
    sigma: float
    hidden: int = 128

    @nn.compact
    def __call__(self, z, t, s):
        z = z.reshape(-1, 1)
        t = t.reshape(-1, 1)
        z_enc = hl_gauss_encode(z, self.bin_lo, self.bin_hi, self.sigma)  # (B, N_BINS)
        t_enc = fourier_embed(t)  # (B, FOURIER_DIM)
        s_enc = nn.Embed(num_embeddings=self.n_states, features=16)(s) if self.n_states > 1 \
            else jnp.zeros((s.shape[0], 1))
        h = jnp.concatenate([z_enc, t_enc, s_enc], axis=-1)
        h = nn.gelu(nn.Dense(self.hidden)(h))
        h = nn.gelu(nn.Dense(self.hidden)(h))
        v = nn.Dense(1)(h)
        return v.squeeze(-1)  # scalar output, per paper: "output is still scalar like baselines"


def euler_integrate(model, params, z0, s, steps=K_FLOW_STEPS):
    """Eq 4.1: z(j/K) = z((j-1)/K) + (1/K)*v_theta((j-1)/K, z((j-1)/K)|s)."""
    z = z0
    for j in range(steps):
        t = jnp.full((z0.shape[0],), j / steps)
        v = model.apply({"params": params}, z, t, s)
        z = z + (1.0 / steps) * v
    return z


def collect_batch(env, batch_size, n_states):
    states, rewards, next_states, dones = [], [], [], []
    for _ in range(batch_size):
        s, _ = env.reset()
        next_obs, r, terminated, truncated, _ = env.step(0)
        states.append(int(s)); rewards.append(float(r))
        next_states.append(int(next_obs)); dones.append(float(terminated or truncated))
    return (jnp.array(states, dtype=jnp.int32), jnp.array(rewards, dtype=jnp.float32),
            jnp.array(next_states, dtype=jnp.int32), jnp.array(dones, dtype=jnp.float32))


def train_floq(env_name, gamma, seed, steps, eval_state, n_states, l, u,
               batch_size=256, n_eval_samples=4000, log_every=0,
               true_mean=None, on_checkpoint=None, ckpt_log=None):
    env = make_env(env_name, gamma)
    env.reset(seed=seed)
    sigma = (u - l) / N_BINS * 6.0  # covers a moderate multi-bin spread, toy-scale analog of paper's sigma=16

    model = FloqVelocity(n_states=n_states, bin_lo=l, bin_hi=u, sigma=sigma)
    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)
    z0 = jnp.zeros((1,)); t0 = jnp.zeros((1,)); s0 = jnp.zeros((1,), dtype=jnp.int32)
    params = model.init(init_rng, z0, t0, s0)["params"]
    target_params = params
    tx = optax.adam(3e-4)
    opt_state = tx.init(params)

    @jax.jit
    def train_step(params, target_params, opt_state, rng, states, rewards, next_states, dones):
        rng, z0_rng, zprime_rng, t_rng = jax.random.split(rng, 4)
        B = states.shape[0]
        z0_ = jax.random.uniform(z0_rng, (B,), minval=l, maxval=u)

        # target: average M_TARGET_SAMPLES independent flow integrations from s'
        # through the TARGET network, per Algorithm 1
        zprime0 = jax.random.uniform(zprime_rng, (B * M_TARGET_SAMPLES,), minval=l, maxval=u)
        s_rep = jnp.repeat(next_states, M_TARGET_SAMPLES)
        q_next = euler_integrate(model, target_params, zprime0, s_rep, steps=K_FLOW_STEPS)
        q_next = q_next.reshape(B, M_TARGET_SAMPLES).mean(axis=1)
        z1 = rewards + gamma * (1.0 - dones) * jax.lax.stop_gradient(q_next)

        t = jax.random.uniform(t_rng, (B,))
        z_t = (1.0 - t) * z0_ + t * z1
        v_target = z1 - z0_

        def loss_fn(p):
            v_pred = model.apply({"params": p}, z_t, t, states)
            return jnp.mean((v_pred - jax.lax.stop_gradient(v_target)) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = tx.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        new_target = jax.tree_util.tree_map(lambda p, tp: TAU * p + (1 - TAU) * tp, params, target_params)
        return params, new_target, opt_state, rng, loss

    ckpt_log = ckpt_log if ckpt_log is not None else []
    for step in range(steps):
        states, rewards, next_states, dones = collect_batch(env, batch_size, n_states)
        params, target_params, opt_state, rng, loss = train_step(
            params, target_params, opt_state, rng, states, rewards, next_states, dones)
        if log_every and step % log_every == 0:
            eval_z0 = jax.random.uniform(jax.random.PRNGKey(step), (500,), minval=l, maxval=u)
            eval_s = jnp.full((500,), eval_state, dtype=jnp.int32)
            q_eval = euler_integrate(model, params, eval_z0, eval_s, steps=K_FLOW_STEPS)
            mean_q = float(np.mean(q_eval))
            bias_pct = 100 * (mean_q - true_mean) / true_mean if true_mean else None
            ckpt_log.append({"step": step, "mean": mean_q, "bias_pct": bias_pct, "loss": float(loss)})
            print(f"    step={step:>8} mean={mean_q:.3f} bias={bias_pct:+.2f}% loss={float(loss):.5f}", flush=True)
            if on_checkpoint:
                on_checkpoint()

    final_z0 = jax.random.uniform(jax.random.PRNGKey(99999), (n_eval_samples,), minval=l, maxval=u)
    final_s = jnp.full((n_eval_samples,), eval_state, dtype=jnp.int32)
    learned = euler_integrate(model, params, final_z0, final_s, steps=K_FLOW_STEPS)
    return np.asarray(learned), ckpt_log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(ENV_DEFAULTS.keys()), default="discrete_mc")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--out_path", type=str, default=None)
    args = p.parse_args()

    defaults = ENV_DEFAULTS[args.env]
    gamma = args.gamma if args.gamma is not None else defaults["gamma"]
    eval_state = defaults["eval_state"]
    n_states = defaults["n_states"]
    out_path = Path(args.out_path or f"results/real_floq_{args.env}_g{gamma}_20260917.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env_for_oracle = make_env(args.env, gamma)
    true_returns = oracle_samples(args.env, env_for_oracle, gamma, 20000, args.seed, eval_state)
    true_mean = float(np.mean(true_returns))
    # heuristic from the paper (Sec 4.3): u=Qmax, l chosen to maximize width
    # while overlapping target range -- our returns are non-negative, so
    # l=0, u=a conservative upper bound on the true return's support
    l, u = 0.0, float(true_returns.max()) * 1.3
    print(f"=== env={args.env} gamma={gamma} true_mean={true_mean:.4f} noise_range=[{l:.2f},{u:.2f}] ===",
          flush=True)

    ckpt_log = []

    def on_checkpoint():
        with open(out_path, "w") as f:
            json.dump({"env": args.env, "gamma": gamma, "true_mean": true_mean, "noise_range": [l, u],
                        "ckpt_log": ckpt_log, "done": False}, f)

    t0 = _time.time()
    learned, ckpt_log = train_floq(args.env, gamma, args.seed, args.steps, eval_state, n_states, l, u,
                                    batch_size=args.batch_size, log_every=args.log_every,
                                    true_mean=true_mean, on_checkpoint=on_checkpoint, ckpt_log=ckpt_log)
    lmean, lstd = float(learned.mean()), float(learned.std())
    bias_pct = 100 * (lmean - true_mean) / true_mean
    w1 = float(wasserstein_distance(learned, true_returns))
    print(f"REAL FLOQ [{args.env} gamma={gamma}]: mean={lmean:.4f} std={lstd:.4f} "
          f"bias={bias_pct:+.2f}% w1={w1:.4f} ({_time.time()-t0:.0f}s)", flush=True)

    with open(out_path, "w") as f:
        json.dump({"env": args.env, "gamma": gamma, "true_mean": true_mean, "noise_range": [l, u],
                    "learned_mean": lmean, "learned_std": lstd, "bias_pct": bias_pct, "w1": w1, "done": True,
                    "ckpt_log": ckpt_log, "learned_samples": learned.tolist()}, f)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
