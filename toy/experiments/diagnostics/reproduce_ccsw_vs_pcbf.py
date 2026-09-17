# reproduce_ccsw_vs_pcbf.py
"""Fast, small-scale check of the CC-SW-vs-PCBF crossover's kappa=1 result.

Checks this project's own matched-bootstrap crossover sweep
(bernoulli/solitaire/discrete_mc, kappa=1) at a reduced scale: does CC-SW
(retimed query, independent noise) achieve lower W1 distance to the true
return distribution than PCBF (same_time query, shared noise)? See
agent/jax_agent_ccsw.py's module docstring for the (coupling, query) ->
method map this checks a slice of. See RESULTS.md in this directory for a
committed run and an honest discussion of what this reduced scale does and
doesn't show (short version: mixed at 2000 steps, most likely
under-convergence rather than a contradiction -- increase --steps for a
sharper check).

This is a SMALL-SCALE reproduction (a handful of seeds, thousands not tens-
of-thousands of training steps) meant to demonstrate the qualitative
direction quickly and reproducibly -- not the original paper-grade
statistical treatment (which used matched-bootstrap significance testing
with 5+ independent seeds per cell, leave-one-seed-out cross-validation, and
tens of thousands of training steps per cell, run on GPU infrastructure
outside this repo). Increase --seeds and --steps for a more powerful check.

Writes results/ccsw_vs_pcbf_results.json (raw per-seed W1 values) and
results/ccsw_vs_pcbf_summary.png (a bar chart of the summary table) into
--out_dir.

Usage:
    python reproduce_ccsw_vs_pcbf.py
    python reproduce_ccsw_vs_pcbf.py --seeds 10 --steps 20000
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
    # name -> (constructor, gamma, eval_state, n_theoretical_or_mc_samples)
    "bernoulli": (lambda: SingleStateBernoulliEnv(gamma=0.5), 0.5, 0, 5000),
    "solitaire": (lambda: SolitaireDiceEnv(gamma=0.9), 0.9, 0, 5000),
    "discrete_mc": (lambda: DiscreteMCEnv(n=20), 0.95, 10, 20000),  # exact law: samples are cheap
}

# kappa=1 (full bootstrap strength) is where the original sweep found CC-SW
# winning decisively on all three envs; see
# project_ccsw_pcbf_crossover_matched_bootstrap.md in this project's own
# research notes for the full matched-bootstrap statistical treatment this
# reproduces the qualitative direction of.
METHODS = {
    "cc_sw": dict(kappa=1.0, noise_correlation=0.0, query="retimed"),
    "pcbf": dict(kappa=1.0, noise_correlation=1.0, query="same_time"),
}


def train_and_eval(env_name, method_name, seed, steps, n_eval_samples=2000):
    make_env, gamma, eval_state, gt_samples = ENVS[env_name]
    # COMMON RANDOM NUMBERS, matching e8_diagonal_matched.py:187-188
    # ("CRN: same seed across all arms"). Without these two lines the env's
    # RNG is unseeded, so cc_sw and pcbf train on DIFFERENT data at the same
    # nominal seed -- the comparison is not paired, and repeated runs of the
    # same seed do not reproduce (measured: 11.07768 vs 11.06516 before this
    # fix). _sample_batch draws from the env, so the env seed is what matters.
    np.random.seed(seed)
    env = make_env()
    env.reset(seed=seed)
    agent = JaxCCSWFlowRL.create_with_kappa_rho(
        env=env, batch_size=512, gamma=gamma, seed=seed, **METHODS[method_name]
    )
    for _ in range(steps):
        agent.train_step()

    if env_name == "discrete_mc":
        # MATCH e8_diagonal_matched.py's PROTOCOL: average W1 over ALL
        # non-terminal states, not a single one. The original swept every
        # non-terminal state and returned np.mean; evaluating only
        # eval_state=10 measures a different statistic -- state 10 is the
        # EXTREME of an 18-state population whose exact return means span
        # 1.494 to 19.159, so a single-state number and the average can order
        # oppositely with no change in agent behaviour.
        #
        # Ground truth is now the EXACT law (DiscreteMCEnv gained
        # has_theoretical_distribution / sample_theoretical_distribution),
        # so this no longer silently falls back to unseeded Monte Carlo.
        w1s = []
        for st in range(1, env.n - 1):          # states 0 and n-1 are terminal
            learned_s = get_learned_distribution_flow(
                agent, state=st, n_samples=n_eval_samples)
            true_s = get_mc_return_distribution(
                env, policy=lambda obs: 0, n_episodes=gt_samples,
                gamma=gamma, start_state=st,
            )
            w1s.append(wasserstein_distance(learned_s, true_s))
        return float(np.mean(w1s))

    learned = get_learned_distribution_flow(agent, state=eval_state, n_samples=n_eval_samples)
    true_returns = get_mc_return_distribution(
        env, policy=lambda obs: 0, n_episodes=gt_samples,
        gamma=gamma, start_state=None,
    )
    return wasserstein_distance(learned, true_returns)


def make_plot(results, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    envs = list(results.keys())
    ccsw_means = [np.mean(results[e]["cc_sw"]) for e in envs]
    ccsw_stds = [np.std(results[e]["cc_sw"]) for e in envs]
    pcbf_means = [np.mean(results[e]["pcbf"]) for e in envs]
    pcbf_stds = [np.std(results[e]["pcbf"]) for e in envs]

    x = np.arange(len(envs))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - width / 2, ccsw_means, width, yerr=ccsw_stds, capsize=4, label="CC-SW")
    ax.bar(x + width / 2, pcbf_means, width, yerr=pcbf_stds, capsize=4, label="PCBF")
    ax.set_xticks(x)
    ax.set_xticklabels(envs)
    ax.set_ylabel("W1 distance to true return distribution (lower is better)")
    ax.set_title("CC-SW vs PCBF at kappa=1 (mean +/- std across seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=5, help="Number of independent seeds per (env, method). "
                   "5 matches the original crossover sweep's own seed count.")
    p.add_argument("--steps", type=int, default=50_000, help="Training steps per run. 50000 matches the "
                   "original crossover sweep's own budget (see RESULTS.md); expect ~15min/run on a single "
                   "GPU at that default, ~7-8h total for the full 3-env x 2-method x 5-seed grid. Use a "
                   "smaller value (e.g. --steps 2000) for a much faster but noisier sanity check.")
    p.add_argument("--envs", nargs="+", default=list(ENVS.keys()), choices=list(ENVS.keys()))
    p.add_argument("--out_dir", type=str, default="results")
    p.add_argument("--seed_offset", type=int, default=0,
                    help="Start seeds at this offset instead of 0 -- lets independent parallel "
                         "jobs each cover a disjoint seed range (e.g. --seeds 1 --seed_offset 3 "
                         "runs only seed 3) for GPU-parallel sharding; merge the resulting JSONs "
                         "afterward. Seed values themselves are unaffected: offset only changes "
                         "which seeds this invocation covers, not the actual seed used per run.")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reproducing CC-SW vs PCBF at kappa=1, {args.seeds} seeds "
          f"(offset {args.seed_offset}), {args.steps} steps/run.\n")
    print(f"{'env':<14}{'cc_sw W1':<14}{'pcbf W1':<14}{'diff (cc_sw-pcbf)':<20}{'CC-SW wins?'}")
    print("-" * 78)

    results = {}
    for env_name in args.envs:
        ccsw_w1s, pcbf_w1s, diffs = [], [], []
        for seed in range(args.seed_offset, args.seed_offset + args.seeds):
            # PER-SEED PROGRESS. Previously this script printed NOTHING until the
            # entire seed loop finished, so a multi-hour run gave no signal at all
            # -- indistinguishable from a hang, and impossible to estimate an ETA
            # from. That cost real uncertainty during the 2026-08-25 run. Prints
            # only; no behavioural change.
            _t0 = _time.time()
            w1_ccsw = train_and_eval(env_name, "cc_sw", seed, args.steps)
            _t1 = _time.time()
            print(f"  [{env_name} seed {seed}] cc_sw W1={w1_ccsw:.4f} "
                  f"({_t1-_t0:.0f}s)", flush=True)
            w1_pcbf = train_and_eval(env_name, "pcbf", seed, args.steps)
            _t2 = _time.time()
            print(f"  [{env_name} seed {seed}] pcbf  W1={w1_pcbf:.4f} "
                  f"({_t2-_t1:.0f}s)  diff(cc_sw-pcbf)={w1_ccsw-w1_pcbf:+.4f}"
                  f"  elapsed_total={_t2-_t0:.0f}s", flush=True)
            ccsw_w1s.append(w1_ccsw)
            pcbf_w1s.append(w1_pcbf)
            diffs.append(w1_ccsw - w1_pcbf)
        diffs_arr = np.array(diffs)
        results[env_name] = {"cc_sw": ccsw_w1s, "pcbf": pcbf_w1s, "diffs": diffs}
        mean_diff = diffs_arr.mean()
        wins = int((diffs_arr < 0).sum())
        print(f"{env_name:<14}{np.mean(ccsw_w1s):<14.4f}{np.mean(pcbf_w1s):<14.4f}"
              f"{mean_diff:<20.4f}{wins}/{len(diffs_arr)} seeds favor CC-SW")

    print("\nNegative diff (cc_sw W1 - pcbf W1 < 0) means CC-SW is closer to the true")
    print("return distribution, i.e. CC-SW wins -- matching the original crossover's")
    print("finding at kappa=1. A single run's noise means don't over-read any one")
    print("seed; look at the sign pattern across seeds, and increase --seeds for a")
    print("sharper check.")

    results_path = out_dir / "ccsw_vs_pcbf_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "seeds": args.seeds, "steps": args.steps, "envs": args.envs,
            "methods": METHODS, "results": results,
        }, f, indent=2)
    print(f"\nRaw results written to {results_path}")

    plot_path = out_dir / "ccsw_vs_pcbf_summary.png"
    make_plot(results, plot_path)
    print(f"Summary plot written to {plot_path}")


if __name__ == "__main__":
    main()
