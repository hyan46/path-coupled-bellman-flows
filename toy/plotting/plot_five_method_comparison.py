# plot_five_method_comparison.py
"""Renders the discrete_mc_five_method_comparison.py output: per-gamma PDF
overlays (KDE, learned vs true) + a summary table (mean, bias%, W1) as PNGs
and a combined markdown summary.

Usage:
    python plot_five_method_comparison.py --in_path results/discrete_mc_five_method_20260917.json \
        --out_dir results/figures/discrete_mc_five_method_20260917
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

METHOD_LABELS = {
    "rho0": "CC-SW (rho=0)",
    "pcbf": "PCBF (rho=1, retimed-corr)",
    "real_bcfm": "real BCFM (kappa=0, rho=1)",
    "value_flow": "Value Flow (DCFM)",
    "floq": "Floq / scalar TD(0)",
}
METHOD_COLORS = {
    "rho0": "#1f77b4",
    "pcbf": "#ff7f0e",
    "real_bcfm": "#2ca02c",
    "value_flow": "#9467bd",
    "floq": "#d62728",
}
METHOD_ORDER = ["rho0", "pcbf", "real_bcfm", "value_flow", "floq"]


def kde_pdf(samples, grid):
    samples = np.asarray(samples, dtype=np.float64)
    if np.std(samples) < 1e-8:
        # degenerate (e.g. floq's point mass) -- render as a spike
        return None
    kde = gaussian_kde(samples)
    return kde(grid)


def plot_gamma(gamma_key, gdata, out_dir):
    true_samples = np.asarray(gdata["true_samples_head"])
    true_mean = gdata["true_mean"]
    runs = gdata["runs"]

    all_samples = [true_samples] + [np.asarray(r["learned_samples"]) for r in runs.values()]
    lo = min(s.min() for s in all_samples)
    hi = max(s.max() for s in all_samples)
    pad = 0.05 * (hi - lo + 1e-6)
    grid = np.linspace(lo - pad, hi + pad, 600)

    fig, ax = plt.subplots(figsize=(9, 6))
    true_pdf = kde_pdf(true_samples, grid)
    ax.plot(grid, true_pdf, color="black", lw=2.5, label=f"TRUE (mean={true_mean:.3f})", zorder=10)
    ax.axvline(true_mean, color="black", lw=1, ls=":", alpha=0.6)

    for method in METHOD_ORDER:
        if method not in runs:
            continue
        r = runs[method]
        samples = np.asarray(r["learned_samples"])
        color = METHOD_COLORS[method]
        label = f"{METHOD_LABELS[method]}  bias={r['bias_pct']:+.1f}%  W1={r['w1']:.3f}"
        pdf = kde_pdf(samples, grid)
        if pdf is None:
            ax.axvline(samples.mean(), color=color, lw=2, label=label + "  (point est.)")
        else:
            ax.plot(grid, pdf, color=color, lw=1.8, label=label)

    ax.set_title(f"discrete_mc, gamma={gamma_key}, state=10 -- learned vs true return distribution")
    ax.set_xlabel("return")
    ax.set_ylabel("density")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    out_path = out_dir / f"pdf_gamma_{gamma_key}.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def build_table(all_results):
    lines = ["| gamma | method | mean | bias % | W1 | std |",
             "|---|---|---|---|---|---|"]
    for gamma_key, gdata in all_results.items():
        true_mean = gdata["true_mean"]
        lines.append(f"| {gamma_key} | TRUE | {true_mean:.4f} | 0.00 | 0.00 | {gdata['true_std']:.4f} |")
        for method in METHOD_ORDER:
            if method not in gdata["runs"]:
                continue
            r = gdata["runs"][method]
            lines.append(f"| {gamma_key} | {METHOD_LABELS[method]} | {r['learned_mean']:.4f} | "
                         f"{r['bias_pct']:+.2f} | {r['w1']:.4f} | {r['learned_std']:.4f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_path", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.in_path) as f:
        all_results = json.load(f)

    fig_paths = []
    for gamma_key, gdata in all_results.items():
        fig_paths.append(plot_gamma(gamma_key, gdata, out_dir))
        print(f"wrote {fig_paths[-1]}")

    table_md = build_table(all_results)
    table_path = out_dir / "summary_table.md"
    with open(table_path, "w") as f:
        f.write(table_md + "\n")
    print(f"wrote {table_path}")
    print()
    print(table_md)


if __name__ == "__main__":
    main()
