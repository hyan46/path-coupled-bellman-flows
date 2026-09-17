# kappa_ode_steps_tradeoff.py
"""Test-time compute efficiency: for CC-SW (query="retimed", rho=0 fixed)
trained at each kappa in a grid, PLUS a separate PCBF reference model
(kappa=1, rho=1, query="same_time"), evaluate each SAME trained model at
multiple ODE-solve step counts (1,2,4,8,16,32) and record how W1 (learned
vs CORRECTED oracle distribution) degrades/improves with fewer/more
integration steps at inference time. This directly compares CC-SW's
kappa-sweep against PCBF's specific (kappa=1,rho=1,same_time) construction
for test-time compute robustness -- do they degrade the same way as ODE
steps shrink, or does one tolerate fewer steps better?

Trains once per model (the expensive part); evaluation across ode_steps
values is cheap (just re-running the ODE integrator on the same trained
params), so this is a single training pass x 6 free eval points per model,
not 6x the training cost.

Checkpoints incrementally: each (model, ode_steps) cell is written to disk
as soon as it's computed.

Environments: discrete_mc (gamma=0.995 default, corrected kmax=6000 oracle),
solitaire (gamma=0.9, exact geometric closed-form oracle -- bypasses the
env's own buggy sample_theoretical_distribution, see real_bcfm.py), and
bernoulli (gamma=0.5, exact Uniform(0,2) closed form via the env's own
sample_theoretical_distribution -- verified correct at gamma=0.5, no known
bug at this gamma).

Usage:
    python kappa_ode_steps_tradeoff.py --env discrete_mc --gamma 0.995 --seed 0 --steps 50000
    python kappa_ode_steps_tradeoff.py --env solitaire --seed 0 --steps 50000
    python kappa_ode_steps_tradeoff.py --env bernoulli --seed 0 --steps 50000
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
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.single_state_bernoulli_env import SingleStateBernoulliEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_models import ode_solve

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required")

KMAX_CORRECTED = 6000
KAPPA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
ODE_STEPS_GRID = [1, 2, 4, 8, 16, 32]

# models trained/evaluated: each CC-SW kappa point (rho=0, retimed) plus a
# separate PCBF reference (kappa=1, rho=1, same_time)
MODELS = {f"ccsw_k{k}": dict(kappa=k, noise_correlation=0.0, query="retimed") for k in KAPPA_GRID}
MODELS["pcbf"] = dict(kappa=1.0, noise_correlation=1.0, query="same_time")

ENV_DEFAULTS = {
    "discrete_mc": dict(gamma=0.995, eval_state=10),
    "solitaire": dict(gamma=0.9, eval_state=0),
    "bernoulli": dict(gamma=0.5, eval_state=0),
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
    """Exact geometric closed form -- bypasses solitaire_dice_env.py's own
    buggy sample_theoretical_distribution (confirmed off-by-one bug)."""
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


def sample_at_ode_steps(agent, state, n_samples, ode_steps, eval_seed=42):
    """Same construction as jax_evaluation.get_learned_distribution_flow,
    but with an arbitrary, explicit ODE step count instead of the trained
    agent's own fixed eval_ode_steps."""
    rng = jax.random.PRNGKey(eval_seed)
    eps_samples = jax.random.normal(rng, (n_samples, 1))
    s = jnp.array([state] * n_samples, dtype=jnp.int32)
    a = None
    if agent.n_actions > 1:
        a = jnp.zeros((n_samples,), dtype=jnp.int32)
    x = ode_solve(agent.model.apply, agent.state.params, eps_samples, s=s, a=a, steps=ode_steps)
    return np.asarray(x).flatten()


def load_existing(out_path):
    if out_path.exists():
        with open(out_path) as f:
            return json.load(f)
    return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(ENV_DEFAULTS.keys()), default="discrete_mc")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--n_eval_samples", type=int, default=4000)
    p.add_argument("--out_path", type=str, default=None)
    args = p.parse_args()

    defaults = ENV_DEFAULTS[args.env]
    gamma = args.gamma if args.gamma is not None else defaults["gamma"]
    eval_state = defaults["eval_state"]
    out_path = Path(args.out_path or f"results/kappa_ode_steps_tradeoff_{args.env}_20260917.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = load_existing(out_path)

    env = make_env(args.env, gamma)
    env.reset(seed=args.seed)
    true_returns = oracle_samples(args.env, env, gamma, 20000, args.seed, eval_state)
    true_mean = float(np.mean(true_returns))
    print(f"=== env={args.env} gamma={gamma} oracle mean={true_mean:.4f} ===", flush=True)

    if "meta" not in results:
        results["meta"] = {"env": args.env, "gamma": gamma, "true_mean": true_mean,
                            "models": list(MODELS.keys()), "ode_steps_grid": ODE_STEPS_GRID}
    results.setdefault("cells", {})

    for model_name, kwargs in MODELS.items():
        if all(f"{model_name}_ode{n}" in results["cells"] for n in ODE_STEPS_GRID):
            print(f"[{model_name}] all ode_steps done, skipping training", flush=True)
            continue

        t0 = _time.time()
        np.random.seed(args.seed)
        env.reset(seed=args.seed)
        agent = JaxCCSWFlowRL.create_with_kappa_rho(
            env=env, batch_size=512, gamma=gamma, seed=args.seed, **kwargs)
        for _ in range(args.steps):
            agent.train_step()
        print(f"[{model_name}] trained in {_time.time()-t0:.0f}s, now evaluating at ode_steps={ODE_STEPS_GRID}",
              flush=True)

        for ode_steps in ODE_STEPS_GRID:
            cell_key = f"{model_name}_ode{ode_steps}"
            if cell_key in results["cells"]:
                continue
            t1 = _time.time()
            learned = sample_at_ode_steps(agent, eval_state, args.n_eval_samples, ode_steps)
            lmean, lstd = float(learned.mean()), float(learned.std())
            bias_pct = 100 * (lmean - true_mean) / true_mean
            w1 = float(wasserstein_distance(learned, true_returns))
            print(f"  [{model_name} ode_steps={ode_steps:>2}] mean={lmean:.4f} bias={bias_pct:+.2f}% "
                  f"w1={w1:.4f} ({_time.time()-t1:.2f}s eval)", flush=True)
            results["cells"][cell_key] = {
                "model": model_name, **kwargs, "ode_steps": ode_steps, "learned_mean": lmean,
                "learned_std": lstd, "bias_pct": bias_pct, "w1": w1,
            }
            with open(out_path, "w") as f:
                json.dump(results, f)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
