# reproduce_ccsw_rho_isolation.py
"""Isolates the rho (noise_correlation) effect WITHIN the retimed query,
holding kappa=1 and query="retimed" fixed -- the comparison
reproduce_ccsw_vs_pcbf.py does NOT make (that script varies query AND rho
together: cc_sw=retimed+rho0 vs pcbf=same_time+rho1).

This directly re-tests, at the same n=5 CRN methodology that produced the
2026-09-15 canonical CC-SW(retimed,rho=0) vs PCBF(same_time,rho=1)
confirmatory result, the narrower claim: "CC-SW (rho=0) beats CC-SW (rho=1)"
-- i.e. does retimed+rho=0 beat retimed+rho=1, with query held fixed at
retimed for both arms? That claim was previously only supported by old
pooled (non-CRN, non-paired) data -- Tier-3/unconfirmed per this project's
own evidence ledger.

Also logs std(learned samples) per arm/seed, to directly test the proposed
Type-B dispersion-collapse mechanism (rho=1 -> eps_succ correlated with
eps_path -> near-deterministic ODE transport -> successor-sample diversity
collapses across bootstrap refresh cycles -> smaller sd). If that mechanism
is real, we expect sd(rho1) << sd(rho0) at matched seeds, roughly tracking
the ~0.38 sd_ratio already measured for the (retimed,rho0) vs (same_time,rho1)
canonical contrast -- though this isolates rho alone, so the ratio need not
match exactly.

Usage:
    python reproduce_ccsw_rho_isolation.py --seeds 5 --steps 50000
"""
import argparse
import json
import sys
from pathlib import Path

import time as _time
import numpy as np

sys.path.insert(0, ".")
from gym_environments.single_state_bernoulli_env import SingleStateBernoulliEnv
from gym_environments.solitaire_dice_env import SolitaireDiceEnv
from gym_environments.discrete_mc_env import DiscreteMCEnv
from agent.jax_agent_ccsw import JaxCCSWFlowRL
from jax_evaluation import get_mc_return_distribution, get_learned_distribution_flow

try:
    from scipy.stats import wasserstein_distance
except ImportError:
    raise SystemExit("scipy is required: pip install scipy")


ENVS = {
    "bernoulli": (lambda: SingleStateBernoulliEnv(gamma=0.5), 0.5, 0, 5000),
    "solitaire": (lambda: SolitaireDiceEnv(gamma=0.9), 0.9, 0, 5000),
    "discrete_mc": (lambda: DiscreteMCEnv(n=20), 0.95, 10, 20000),
}

# Both arms: query="retimed", kappa=1.0 (full bootstrap strength, matching
# the canonical sweep). ONLY noise_correlation (rho) differs. This is the
# minimal-pair contrast reproduce_ccsw_vs_pcbf.py does not isolate.
METHODS = {
    "rho0": dict(kappa=1.0, noise_correlation=0.0, query="retimed"),
    "rho1": dict(kappa=1.0, noise_correlation=1.0, query="retimed"),
}


def train_and_eval(env_name, method_name, seed, steps, n_eval_samples=2000):
    make_env, gamma, eval_state, gt_samples = ENVS[env_name]
    np.random.seed(seed)
    env = make_env()
    env.reset(seed=seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=seed, **METHODS[method_name]
    )
    for _ in range(steps):
        agent.train_step()

    if env_name == "discrete_mc":
        w1s, sds = [], []
        for st in range(1, env.n - 1):
            learned_s = get_learned_distribution_flow(
                agent, state=st, n_samples=n_eval_samples)
            true_s = get_mc_return_distribution(
                env, policy=lambda obs: 0, n_episodes=gt_samples,
                gamma=gamma, start_state=st,
            )
            w1s.append(wasserstein_distance(learned_s, true_s))
            sds.append(float(np.std(learned_s)))
        return float(np.mean(w1s)), float(np.mean(sds))

    learned = get_learned_distribution_flow(agent, state=eval_state, n_samples=n_eval_samples)
    true_returns = get_mc_return_distribution(
        env, policy=lambda obs: 0, n_episodes=gt_samples,
        gamma=gamma, start_state=None,
    )
    return wasserstein_distance(learned, true_returns), float(np.std(learned))


def make_plot(results, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    envs = list(results.keys())
    rho0_means = [np.mean(results[e]["rho0"]["w1"]) for e in envs]
    rho0_stds = [np.std(results[e]["rho0"]["w1"]) for e in envs]
    rho1_means = [np.mean(results[e]["rho1"]["w1"]) for e in envs]
    rho1_stds = [np.std(results[e]["rho1"]["w1"]) for e in envs]

    x = np.arange(len(envs))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - width / 2, rho0_means, width, yerr=rho0_stds, capsize=4, label="retimed, rho=0")
    ax.bar(x + width / 2, rho1_means, width, yerr=rho1_stds, capsize=4, label="retimed, rho=1")
    ax.set_xticks(x)
    ax.set_xticklabels(envs)
    ax.set_ylabel("W1 distance to true return distribution (lower is better)")
    ax.set_title("Within-retimed rho isolation: rho=0 vs rho=1 (kappa=1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--envs", nargs="+", default=list(ENVS.keys()), choices=list(ENVS.keys()))
    p.add_argument("--out_dir", type=str, default="results")
    p.add_argument("--seed_offset", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "ccsw_rho_isolation_results.json"

    print(f"Isolating rho within retimed query at kappa=1, {args.seeds} seeds "
          f"(offset {args.seed_offset}), {args.steps} steps/run.\n")
    print(f"{'env':<14}{'rho0 W1':<12}{'rho1 W1':<12}{'diff(rho0-rho1)':<18}"
          f"{'rho0 sd':<10}{'rho1 sd':<10}{'sd_ratio':<10}{'rho0 wins?'}")
    print("-" * 96)

    results = {}
    for env_name in args.envs:
        rho0_w1s, rho1_w1s, diffs = [], [], []
        rho0_sds, rho1_sds = [], []
        for seed in range(args.seed_offset, args.seed_offset + args.seeds):
            _t0 = _time.time()
            w1_rho0, sd_rho0 = train_and_eval(env_name, "rho0", seed, args.steps)
            _t1 = _time.time()
            print(f"  [{env_name} seed {seed}] rho0 W1={w1_rho0:.4f} sd={sd_rho0:.4f} "
                  f"({_t1-_t0:.0f}s)", flush=True)
            w1_rho1, sd_rho1 = train_and_eval(env_name, "rho1", seed, args.steps)
            _t2 = _time.time()
            print(f"  [{env_name} seed {seed}] rho1 W1={w1_rho1:.4f} sd={sd_rho1:.4f} "
                  f"({_t2-_t1:.0f}s)  diff(rho0-rho1)={w1_rho0-w1_rho1:+.4f}"
                  f"  sd_ratio(rho1/rho0)={sd_rho1/sd_rho0 if sd_rho0 else float('nan'):.3f}"
                  f"  elapsed_total={_t2-_t0:.0f}s", flush=True)
            rho0_w1s.append(w1_rho0)
            rho1_w1s.append(w1_rho1)
            diffs.append(w1_rho0 - w1_rho1)
            rho0_sds.append(sd_rho0)
            rho1_sds.append(sd_rho1)

            # Checkpoint incrementally after EVERY seed -- do not wait for the
            # full env/seed grid to finish before writing anything (project
            # standing rule: a multi-hour sweep must not lose all progress on
            # interruption).
            partial = dict(results)
            partial[env_name] = {
                "rho0": {"w1": rho0_w1s, "sd": rho0_sds},
                "rho1": {"w1": rho1_w1s, "sd": rho1_sds},
                "diffs": diffs,
            }
            with open(results_path, "w") as f:
                json.dump({
                    "seeds_completed_this_env": len(rho0_w1s),
                    "seed_offset": args.seed_offset,
                    "steps": args.steps, "envs": args.envs,
                    "methods": METHODS, "results": partial,
                }, f, indent=2)

        diffs_arr = np.array(diffs)
        results[env_name] = {
            "rho0": {"w1": rho0_w1s, "sd": rho0_sds},
            "rho1": {"w1": rho1_w1s, "sd": rho1_sds},
            "diffs": diffs,
        }
        mean_diff = diffs_arr.mean()
        wins = int((diffs_arr < 0).sum())
        mean_sd_ratio = np.mean(np.array(rho1_sds) / np.array(rho0_sds))
        print(f"{env_name:<14}{np.mean(rho0_w1s):<12.4f}{np.mean(rho1_w1s):<12.4f}"
              f"{mean_diff:<18.4f}{np.mean(rho0_sds):<10.4f}{np.mean(rho1_sds):<10.4f}"
              f"{mean_sd_ratio:<10.3f}{wins}/{len(diffs_arr)} seeds favor rho0")

    print("\nNegative diff (rho0 W1 - rho1 W1 < 0) means rho=0 is closer to the true")
    print("return distribution -- i.e. rho=0 wins within retimed. sd_ratio << 1 would")
    print("support the proposed dispersion-collapse mechanism (rho=1 successor")
    print("generation correlated with current noise -> reduced sample diversity).")

    with open(results_path, "w") as f:
        json.dump({
            "seeds": args.seeds, "steps": args.steps, "envs": args.envs,
            "methods": METHODS, "results": results,
        }, f, indent=2)
    print(f"\nRaw results written to {results_path}")

    plot_path = out_dir / "ccsw_rho_isolation_summary.png"
    make_plot(results, plot_path)
    print(f"Summary plot written to {plot_path}")


if __name__ == "__main__":
    main()
