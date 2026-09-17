# plot_kappa_rho_sweep.py
"""Heatmaps (bias% and W1) over the CC-SW kappa x rho grid, per gamma, from
ccsw_kappa_rho_sweep.py's output.

Usage:
    python plot_kappa_rho_sweep.py --in_path results/ccsw_kappa_rho_sweep_g995_20260917.json \
        --out_dir results/figures/ccsw_kappa_rho_sweep_20260917
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_gamma_heatmaps(gamma_key, gdata, out_dir):
    kappa_grid = gdata["kappa_grid"]
    rho_grid = gdata["rho_grid"]
    nk, nr = len(kappa_grid), len(rho_grid)

    bias_grid = np.full((nk, nr), np.nan)
    w1_grid = np.full((nk, nr), np.nan)
    for i, kappa in enumerate(kappa_grid):
        for j, rho in enumerate(rho_grid):
            cell = gdata["cells"].get(f"k{kappa}_r{rho}")
            if cell is None:
                continue
            bias_grid[i, j] = cell["bias_pct"]
            w1_grid[i, j] = cell["w1"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, grid, title, cmap in [
        (axes[0], bias_grid, "bias % (learned mean vs true mean)", "RdBu_r"),
        (axes[1], w1_grid, "W1 distance (learned vs true distribution)", "viridis"),
    ]:
        vmax = np.nanmax(np.abs(grid)) if title.startswith("bias") else np.nanmax(grid)
        vmin = -vmax if title.startswith("bias") else 0
        im = ax.imshow(grid, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(nr)); ax.set_xticklabels(rho_grid)
        ax.set_yticks(range(nk)); ax.set_yticklabels(kappa_grid)
        ax.set_xlabel("rho (noise_correlation)")
        ax.set_ylabel("kappa")
        ax.set_title(title)
        for i in range(nk):
            for j in range(nr):
                v = grid[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                             color="white" if abs(v - (vmin + vmax) / 2) > (vmax - vmin) / 4 else "black")
        fig.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle(f"CC-SW (query=retimed) kappa x rho sweep -- discrete_mc, gamma={gamma_key}, state=10")
    fig.tight_layout()
    out_path = out_dir / f"kappa_rho_heatmap_gamma_{gamma_key}.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_path", type=str, nargs="+", required=True,
                    help="one or more sweep JSON files (e.g. one per gamma)")
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    merged = {}
    for path in args.in_path:
        with open(path) as f:
            merged.update(json.load(f))

    for gamma_key, gdata in merged.items():
        n_done = len(gdata["cells"])
        n_total = len(gdata["kappa_grid"]) * len(gdata["rho_grid"])
        print(f"gamma={gamma_key}: {n_done}/{n_total} cells done")
        if n_done == 0:
            continue
        out_path = plot_gamma_heatmaps(gamma_key, gdata, out_dir)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
