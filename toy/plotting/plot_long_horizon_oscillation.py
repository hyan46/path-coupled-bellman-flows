# plot_long_horizon_oscillation.py
"""Bias-vs-steps and loss-vs-steps curves for the long-horizon (1M-step)
convergence runs -- shows the oscillatory, non-converging behavior directly.

Usage:
    python plot_long_horizon_oscillation.py \
        --in_paths /tmp/lh_final_rho0.json:rho0 /tmp/lh_final_rho1.json:rho1 \
                   /tmp/lh_final_pcbf.json:pcbf /tmp/lh_final_real_bcfm.json:real_bcfm \
        --out_path results/figures/long_horizon_oscillation.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"rho0": "#1f77b4", "rho1": "#ff7f0e", "pcbf": "#2ca02c",
          "real_bcfm": "#d62728", "floq": "#9467bd"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_paths", nargs="+", required=True,
                    help="list of path:label pairs")
    p.add_argument("--out_path", type=str, required=True)
    args = p.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_bias, ax_loss) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    for entry in args.in_paths:
        path, label = entry.split(":")
        d = json.load(open(path))
        run = d["runs"][label]
        ckpts = run["ckpt_log"]
        steps = [c["step"] for c in ckpts]
        bias = [c["bias_pct"] for c in ckpts]
        loss = [c["loss"] for c in ckpts]
        color = COLORS.get(label, None)
        ax_bias.plot(steps, bias, "-o", ms=3, lw=1.3, color=color, label=label)
        ax_loss.plot(steps, loss, "-o", ms=3, lw=1.3, color=color, label=label)

    ax_bias.axhline(0, color="black", lw=1, ls=":")
    ax_bias.set_ylabel("bias % (learned mean vs true mean)")
    ax_bias.set_title("discrete_mc, gamma=0.995, state=10 -- bias vs training steps (1M-step runs)")
    ax_bias.legend(fontsize=9)
    ax_bias.grid(alpha=0.3)

    ax_loss.set_ylabel("mean training loss\n(since last checkpoint)")
    ax_loss.set_xlabel("training step")
    ax_loss.set_title("training loss vs steps -- same runs")
    ax_loss.legend(fontsize=9)
    ax_loss.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
