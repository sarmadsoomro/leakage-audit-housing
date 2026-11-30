#!/usr/bin/env python3
"""Forest plot of the six GB/RF preprocessing-leakage contrasts against the equivalence bounds.

Each cell shows Delta R^2 with a 90% confidence interval, the +/-0.005,
+/-0.01 and +/-0.015 bounds, and the primary equivalence region shaded.

Two modes:
  --no-sig-markers OUT.png   the paper's figure: estimates and exact t-based
                             90% CIs from corrected_inference.csv
                             (Nadeau & Bengio 2003), no significance markers,
                             bound labels above the axes.
  (no arguments)             normal-approximation 90% CIs from tost_sweep.csv,
                             cells marked where the uncorrected paired t-test
                             gives p < 0.05; writes images/fig03_forest.png.

Reads: code/outputs/tost_sweep.csv, corrected_inference.csv, checkpoint_results.csv.
Writes: the PNG named on the command line (default images/fig03_forest.png)
and a PDF next to it.

Usage (from the repository root):
    python -m code.generate_forest_plot --no-sig-markers images/fig03_forest_corrected.png
"""

import ast
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "images" / "fig03_forest.png"
DATA = HERE / "outputs" / "tost_sweep.csv"

Z90 = 1.645

CORRECTED_CSV = HERE / "outputs" / "corrected_inference.csv"
CKPT = HERE / "outputs" / "checkpoint_results.csv"


def _significant_cells():
    """Cells whose uncorrected paired t-test on the CV folds gives p < 0.05."""
    cells = set()
    with open(CKPT, newline="") as f:
        for r in csv.DictReader(f):
            for m in ("GB", "RF"):
                c = ast.literal_eval(r[f"cv_{m.lower()}_folds"])
                k = ast.literal_eval(r[f"cv_{m.lower()}_lk_folds"])
                if stats.ttest_rel(k, c).pvalue < 0.05:
                    cells.add((r["Dataset"], m))
    return cells

BOUNDS = [0.005, 0.01, 0.015]
PRIMARY_BOUND = 0.01

COLOUR_SAFE = ["#0173B2", "#DE8F05", "#029E73", "#D55E00", "#CC78BC", "#CA9161"]


def main(out=OUT, show_sig=True, corrected=False):
    """Draw the forest plot.

    Parameters
    ----------
    out : str or pathlib.Path, optional
        Output PNG path; a PDF is written next to it.
    show_sig : bool, optional
        Mark cells with uncorrected p < 0.05 and draw the legend.
    corrected : bool, optional
        Take estimates and exact 90% CIs from ``corrected_inference.csv``
        instead of normal-approximation CIs from ``tost_sweep.csv``.
    """
    rows = []
    with open(DATA, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["bound"]) == PRIMARY_BOUND:
                rows.append(r)

    order = [
        ("Melbourne", "GB"),
        ("Melbourne", "RF"),
        ("Ames", "GB"),
        ("Ames", "RF"),
        ("King County", "GB"),
        ("King County", "RF"),
    ]
    if corrected:
        with open(CORRECTED_CSV, newline="") as f:
            corrected_rows = {(r["dataset"], r["model"]): r for r in csv.DictReader(f)}
    data = []
    for ds, mdl in order:
        match = [r for r in rows if r["dataset"] == ds and r["model"] == mdl]
        assert len(match) == 1, f"missing {ds}/{mdl}"
        r = match[0]
        if corrected:  # full-precision, Nadeau-Bengio-corrected estimates and CIs
            c = corrected_rows[(ds, mdl)]
            delta, lo, hi = float(c["delta"]), float(c["ci90_lo"]), float(c["ci90_hi"])
        else:
            delta = float(r["delta"])
            se = float(r["se"])
            lo = delta - Z90 * se
            hi = delta + Z90 * se
        data.append((ds, mdl, delta, lo, hi))

    labels = [f"{ds} {mdl}" for ds, mdl, *_ in data]
    deltas = [d[2] for d in data]
    los = [d[3] for d in data]
    his = [d[4] for d in data]
    ys = np.arange(len(data))

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.axvspan(-PRIMARY_BOUND, PRIMARY_BOUND, alpha=0.10, color="#0173B2",
               label=f"Equivalence region ($\\pm${PRIMARY_BOUND})")
    for b in BOUNDS:
        ls = "-" if b == PRIMARY_BOUND else "--"
        lw = 1.2 if b == PRIMARY_BOUND else 0.7
        ax.axvline(b, color="grey", linestyle=ls, linewidth=lw, alpha=0.6)
        ax.axvline(-b, color="grey", linestyle=ls, linewidth=lw, alpha=0.6)

    significant = _significant_cells() if show_sig else set()
    colours = []
    markers = []
    for ds, mdl, *_ in data:
        if (ds, mdl) in significant:
            colours.append("#D55E00")
            markers.append("D")
        else:
            colours.append("#0173B2")
            markers.append("o")

    for i, (d, lo, hi, c, m) in enumerate(zip(deltas, los, his, colours, markers)):
        ax.plot([lo, hi], [i, i], color=c, linewidth=1.5, solid_capstyle="round")
        ax.plot(d, i, marker=m, color=c, markersize=7, zorder=3)

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylim(-0.5, len(data) - 0.5)
    ax.invert_yaxis()

    ax.set_xlabel(r"$\Delta R^2$ (leaky $-$ leakage-free)", fontsize=10)
    ax.set_xlim(-0.018, 0.018)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.005))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.001))
    ax.tick_params(axis="x", labelsize=9)
    ax.axvline(0, color="black", linewidth=0.5)

    bound_labels = []
    for b in BOUNDS:
        if b == PRIMARY_BOUND:
            bound_labels.append(f"$\\pm${b}")
        else:
            bound_labels.append(f"$\\pm${b}")
    if show_sig:
        ax.text(0.01, 0.97, "\n".join(bound_labels), transform=ax.transData,
                fontsize=7, color="grey", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.8))
    else:
        # paper version: label each bound line directly, above the axes (no data overlap)
        for b in BOUNDS:
            for sgn in (-1, 1):
                ax.text(sgn * b, 1.01, f"$\\pm${b}", transform=ax.get_xaxis_transform(),
                        fontsize=7, color="dimgrey", ha="center", va="bottom",
                        fontweight="bold" if b == PRIMARY_BOUND else "normal")

    sig_patch = Line2D([0], [0], marker="D", color="w",
                       markerfacecolor="#D55E00", markersize=7,
                       label="Nominally significant ($p<0.05$)")
    ns_patch = Line2D([0], [0], marker="o", color="w",
                      markerfacecolor="#0173B2", markersize=7,
                      label="Not significant")
    if show_sig:
        ax.legend(handles=[sig_patch, ns_patch], loc="lower right", fontsize=8,
                  framealpha=0.9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    import sys
    # --no-sig-markers OUT.png : the paper's figure (no markers, corrected estimates and CIs)
    if len(sys.argv) == 3 and sys.argv[1] == "--no-sig-markers":
        main(out=sys.argv[2], show_sig=False, corrected=True)
    else:
        main()
