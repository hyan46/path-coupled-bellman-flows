# plot_kappa_ode_steps_tradeoff.py
"""W1-vs-ode_steps line plot: one line per model (CC-SW kappa grid + PCBF),
x-axis log2(ode_steps), from kappa_ode_steps_tradeoff.py's output.

Usage:
    python plot_kappa_ode_steps_tradeoff.py --in_path results/kappa_ode_steps_tradeoff_20260917.json \
        --out_dir results/figures/kappa_ode_steps_tradeoff_20260917
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_path", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.in_path) as f:
        d = json.load(f)

    models = d["meta"]["models"]
    ode_steps_grid = d["meta"]["ode_steps_grid"]
    gamma = d["meta"]["gamma"]

    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for i, model in enumerate(models):
        xs, w1s, biases = [], [], []
        for n in ode_steps_grid:
            cell = d["cells"].get(f"{model}_ode{n}")
            if cell is None:
                continue
            xs.append(n)
            w1s.append(cell["w1"])
            biases.append(cell["bias_pct"])
        if not xs:
            continue
        color = "red" if model == "pcbf" else cmap(i / max(1, len(models) - 1))
        style = "o-" if model == "pcbf" else "o--"
        lw = 2.5 if model == "pcbf" else 1.5
        axes[0].plot(xs, w1s, style, color=color, label=model, linewidth=lw)
        axes[1].plot(xs, np.abs(biases), style, color=color, label=model, linewidth=lw)

    for ax, ylabel, title in [
        (axes[0], "W1 (learned vs true)", "W1 vs ODE-solve steps"),
        (axes[1], "|bias| %", "|mean bias| vs ODE-solve steps"),
    ]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ode_steps_grid)
        ax.set_xticklabels(ode_steps_grid)
        ax.set_xlabel("ODE-solve steps (inference-time compute)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(f"Test-time compute efficiency: discrete_mc gamma={gamma}, state=10")
    fig.tight_layout()
    out_path = out_dir / "kappa_ode_steps_tradeoff.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
