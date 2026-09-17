# plot_diagnose_spike.py
"""Bias, loss (log-scale), and x_prime magnitude vs steps -- from
diagnose_spike_mechanism.py's live-instrumented rho0 run.

Usage:
    python plot_diagnose_spike.py --in_path results/diagnose_spike_20260917.json \
        --out_path results/figures/diagnose_spike.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_path", type=str, required=True)
    p.add_argument("--out_path", type=str, required=True)
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    d = json.load(open(args.in_path))
    log = d["log"]
    steps = [c["step"] for c in log]
    bias = [c["bias_pct"] for c in log]
    loss = [c["loss"] for c in log]
    max_loss = [c["max_loss_since_last"] for c in log]
    max_abs = [c["max_abs"] for c in log]
    mean_abs = [c["mean_abs"] for c in log]

    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)

    axes[0].plot(steps, bias, "-o", ms=2.5, lw=1, color="#1f77b4")
    axes[0].axhline(0, color="black", lw=1, ls=":")
    axes[0].set_ylabel("bias %")
    axes[0].set_title("rho0, discrete_mc gamma=0.995 -- live instrumented diagnostic run")
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, loss, "-o", ms=2.5, lw=1, color="#2ca02c", label="loss (checkpoint step)")
    axes[1].plot(steps, max_loss, "-o", ms=2.5, lw=1, color="#d62728", label="max loss in window since last ckpt")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("training loss (log scale)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].plot(steps, max_abs, "-o", ms=2.5, lw=1, color="#9467bd", label="max |x_prime| in probe batch")
    axes[2].plot(steps, mean_abs, "-o", ms=2.5, lw=1, color="#8c564b", label="mean |x_prime| in probe batch")
    axes[2].set_ylabel("x_prime magnitude")
    axes[2].set_xlabel("training step")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
