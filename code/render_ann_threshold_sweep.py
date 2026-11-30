"""Render the Ames ANN convergence-threshold sensitivity figure.

Same data and layout as ``figures.plot_ann_threshold_sweep``, with the
leakage-free/leaky legend labels used in the paper. No model is trained.

Reads: code/outputs/ann_ames_threshold_sweep.csv.
Writes: images/14_ann_threshold_sweep.png.

Usage (from the repository root):  python -m code.render_ann_threshold_sweep
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import BASE_DIR, OUTPUT_DIR

COLS = ["#2E5FA3", "#E87722", "#2E8B57"]
df = pd.read_csv(OUTPUT_DIR / "ann_ames_threshold_sweep.csv").sort_values("threshold")
fig, ax = plt.subplots(figsize=(8, 5.5))
ax2 = ax.twinx()
ax.plot(df["threshold"], df["delta_r2"], color=COLS[0], marker="o", linewidth=2, markersize=7,
        label="$\\Delta R^2$ (leaky $-$ leakage-free)")
ax.axhline(0, color="black", lw=1, linestyle="--")
ax.set_xlabel("Convergence threshold (val_loss)")
ax.set_ylabel("$\\Delta R^2$", color=COLS[0])
ax2.plot(df["threshold"], df["n_converged_clean"], color=COLS[1], linestyle=":", marker="s",
         markersize=6, label="Converged seeds (leakage-free)")
ax2.plot(df["threshold"], df["n_converged_leaky"], color=COLS[2], linestyle=":", marker="^",
         markersize=6, label="Converged seeds (leaky)")
ax2.set_ylabel("Converged seeds / 15")
ax2.set_ylim(0, 16)
l1, b1 = ax.get_legend_handles_labels(); l2, b2 = ax2.get_legend_handles_labels()
ax.legend(l1 + l2, b1 + b2, fontsize=9, loc="upper right")
ax.set_title("Ames ANN $\\Delta R^2$ Sensitivity to\nConvergence Threshold", fontsize=12, fontweight="bold")
ax.grid(alpha=0.3)
plt.tight_layout()
(BASE_DIR / "images").mkdir(exist_ok=True)
plt.savefig(BASE_DIR / "images" / "14_ann_threshold_sweep.png", dpi=600, bbox_inches="tight")
