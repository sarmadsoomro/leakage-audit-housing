"""Figure functions for the study (matplotlib, Agg backend).

The ``_figNN_*`` functions draw figures from per-dataset result dicts;
``generate_all_figures`` calls the five of them. The ``plot_*`` functions draw
one figure from a stored CSV or dict. Bootstrap CIs are percentile intervals
(``utils.bootstrap_ci``). Reads only what callers pass in; writes PNG files
to code/outputs/figures/ or to the path a caller gives.

Usage::

    from code.figures import generate_all_figures
    generate_all_figures(results, temporal_stats)
"""

from __future__ import annotations

import os
from itertools import cycle

import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from code.config import OUTPUT_DIR
from code.utils import bootstrap_ci
from scipy import stats

# ── Colour palette ────────────────────────────────────────────────────────────
COLS = ["#2E5FA3", "#E87722", "#2E8B57"]

FIGURES_DIR = OUTPUT_DIR / "figures"


# ── Figure 01: Preprocessing Leakage with bootstrap CIs ──────────────────────
def _fig01_preprocessing(results: list[dict], out_dir=None,
                         out_name="01_preprocessing.png", revised=False) -> None:
    """ΔR² bar chart with 95 % bootstrap CIs.

    GB/RF bootstrap the paired per-fold differences (leaky - leakage-free)
    directly, and the bar height is the same paired-CV mean difference the
    CI is centred on (the paired-CV estimand of the main analysis). ANN has no leaky-arm fold
    array (TOST covers only GB/RF) so its bar/CI are holdout delta with CI
    from its own CV levels.
    """
    DS = [r["name"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    for ax, mod, dk, pk, cvk_lf, cvk_lk in zip(
            axes,
            ["ANN", "Gradient Boosting", "Random Forest"],
            ["d_ann", "d_gb", "d_rf"],
            ["p_ann", "p_gb", "p_rf"],
            ["cv_ann", "cv_gb", "cv_rf"],
            [None, "cv_gb_lk", "cv_rf_lk"]):

        deltas, pvals, ci_los, ci_his = [], [], [], []
        for r in results:
            pvals.append(float(r[pk]))
            if cvk_lk is None:
                # ANN: unchanged — holdout delta, CI from CV levels alone.
                delta_val = float(r[dk])
                cv_scores = np.array(r[cvk_lf])
                ci_lo, ci_hi = bootstrap_ci(cv_scores)
                half_width = (ci_hi - ci_lo) / 2
                ci_los.append(delta_val - half_width)
                ci_his.append(delta_val + half_width)
            else:
                # GB/RF: paired-CV mean difference, CI on that same diff.
                # Rounded to 4dp to match bootstrap_ci's own rounding
                # (utils.py) — an unrounded delta can otherwise fall
                # fractionally outside a CI whose bounds rounded to the
                # same value (e.g. delta=1e-5, ci=[0.0000, 0.0000]),
                # which matplotlib's errorbar rejects as a negative yerr.
                diffs = np.array(r[cvk_lk]) - np.array(r[cvk_lf])
                delta_val = round(float(np.mean(diffs)), 4)
                ci_lo, ci_hi = bootstrap_ci(diffs)
                ci_los.append(ci_lo)
                ci_his.append(ci_hi)
            deltas.append(delta_val)

        x    = np.arange(len(DS))
        bars = ax.bar(DS, deltas,
                      color=COLS[:len(DS)],
                      alpha=0.85,
                      edgecolor="white",
                      width=0.5)

        # CI error bars
        yerr_lo = [d - lo for d, lo in zip(deltas, ci_los)]
        yerr_hi = [hi - d for d, hi in zip(deltas, ci_his)]
        ax.errorbar(x, deltas,
                    yerr=[yerr_lo, yerr_hi],
                    fmt="none",
                    color="black",
                    capsize=6,
                    linewidth=1.5,
                    capthick=1.5)

        ax.axhline(0, color="black", lw=1, linestyle="--")
        ax.set_title(
            mod + "\n$\\Delta R^2$ (Leak $-$ No-Leak)",
            fontsize=10, fontweight="bold")
        ax.set_ylabel("$\\Delta R^2$", fontsize=10)
        ax.grid(axis="y", alpha=0.3)

        for bar, d, p, hi in zip(bars, deltas, pvals, ci_his):
            if revised:
                # value label just above the CI whisker (offset in points, so it
                # stays adjacent on every panel scale); no p-value marker.
                ax.annotate(f"{d:.4f}",
                            (bar.get_x() + bar.get_width() / 2, max(hi, d)),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center", va="bottom",
                            fontsize=8, fontweight="bold")
                continue
            sig  = "*" if p < 0.05 else "ns"
            ypos = bar.get_height() + (
                0.001 if d >= 0 else -0.006)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                ypos,
                str(round(d, 4)) + "\n" + sig,
                ha="center", va="bottom",
                fontsize=8, fontweight="bold")

    if revised:
        plt.suptitle("Preprocessing leakage $\\Delta R^2$ across three housing datasets",
                     fontsize=12, fontweight="bold")
        plt.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        plt.suptitle(
            "Preprocessing Leakage $\\Delta R^2$ "
            "Across Three Housing Datasets\n"
            "(Bars = point estimate; "
            "error bars = 95% bootstrap CI; "
            "ns = $p > 0.05$)",
            fontsize=11, fontweight="bold")
        plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir or FIGURES_DIR, out_name),
        dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved:", out_name)


# ── Figure 02: CV Performance ────────────────────────────────────────────────
def _fig02_cv_performance(results: list[dict], out_dir=None,
                          out_name="02_cv_performance.png", p_override=None) -> None:
    """Grouped bar chart of 10-fold CV R² for all models."""
    DS = [r["name"] for r in results]

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(DS))
    w = 0.20

    # GB
    mu_gb  = [float(r["cv_gb_mu"]) for r in results]
    sig_gb = [float(r["cv_gb_sig"]) for r in results]
    ax.bar(x - w * 1.5, mu_gb, w, label="GB",
           color="#E87722", alpha=0.85,
           yerr=sig_gb, capsize=4)

    # RF
    mu_rf  = [float(r["cv_rf_mu"]) for r in results]
    sig_rf = [float(r["cv_rf_sig"]) for r in results]
    ax.bar(x - w * 0.5, mu_rf, w, label="RF",
           color="#2E8B57", alpha=0.85,
           yerr=sig_rf, capsize=4)

    # ANN converged
    mu_ann  = [float(r["cv_ann_mu"]) for r in results]
    sig_ann = [float(r["cv_ann_sig"]) for r in results]
    ax.bar(x + w * 0.5, mu_ann, w,
           label="ANN (CV, converged seeds)",
           color="#2E5FA3", alpha=0.85,
           yerr=sig_ann, capsize=4)

    # ANN all seeds: mean holdout R^2 over all 15 seeds, converged or not
    seeds = pd.read_csv(os.path.join(OUTPUT_DIR, "ann_seed_stability.csv"))
    ann_all = (seeds[seeds["condition"] == "leakage-free"]
               .groupby("dataset")["test_r2"].mean())
    mu_ann_all = [float(ann_all[r["name"]]) for r in results]
    ax.bar(x + w * 1.5, mu_ann_all, w,
           label="ANN (holdout, all 15 seeds)",
           color="#2E5FA3", alpha=0.40,
           hatch="///")

    # Significance markers GB vs ANN (paired t-test on the CV folds, as in
    # run_diagnostics._run_model_comparison)
    for i, (ds, r) in enumerate(zip(DS, results)):
        p = (p_override[ds] if p_override is not None
             else stats.ttest_rel(r["cv_gb"], r["cv_ann"]).pvalue)
        rel = ">" if np.mean(r["cv_gb"]) > np.mean(r["cv_ann"]) else "<"
        ptxt = "p < 0.001" if p < 0.001 else "p = {:.3f}".format(p)
        ax.text(x[i], 0.90,
                "GB " + rel + " ANN, " + ptxt,
                ha="center", va="top", fontsize=10,
                color="red", fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=5,
                transform=ax.get_xaxis_transform())

    ax.set_xticks(x)
    ax.set_xticklabels(DS, fontsize=11)
    ax.set_ylabel("10-Fold CV $R^2$ (Mean $\\pm$ Std)",
                  fontsize=11)
    ax.set_title(
        "Model Performance Across Three Datasets\n"
        "(Leakage-Free Pipeline, 10-Fold CV)",
        fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0.35, 1.05)
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir or FIGURES_DIR, out_name),
        dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved:", out_name)


# ── Figure 03: SPC vs Leakage (right panel = expanding-window temporal) ─────
def _fig03_spc_leakage(results: list[dict]) -> None:
    """Two-panel scatter: preprocessing leakage and temporal ΔR² vs SPC.

    The left panel recomputes the paired-CV mean difference from the
    ``cv_gb``/``cv_gb_lk`` fold arrays (the paired-CV estimand of the main
    analysis, as ``_fig01_preprocessing``).
    """
    DS = [r["name"] for r in results]

    # EWCV temporal deltas from this run's temp_stats (same source as Fig. 4)
    def _ewcv_gb(r):
        return r["temp_stats"]["GB"]["delta"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    spcs    = [float(r["spc"]) for r in results]
    gb_prep = [abs(float(np.mean(np.array(r["cv_gb_lk"]) - np.array(r["cv_gb"]))))
               for r in results]
    gb_temp_ewcv = [_ewcv_gb(r) for r in results]

    for ax, vals, title, ylabel in [
        (axes[0], gb_prep,
         "Preprocessing |$\\Delta R^2$| vs SPC\n"
         "(statistically confirmed negligible)",
         "GB Preprocessing |$\\Delta R^2$|"),
        (axes[1], gb_temp_ewcv,
         "Temporal $\\Delta R^2_{\\text{EWCV}}$ vs SPC\n"
         "(10-fold EWCV mean)",
         "GB Temporal $\\Delta R^2_{\\text{EWCV}}$"),
    ]:
        for i, (spc, v, r) in enumerate(
                zip(spcs, vals, results)):
            ax.scatter(spc, v, color=COLS[i],
                       s=220, zorder=5,
                       label=r["name"],
                       edgecolors="white",
                       linewidths=1.5)
            ax.annotate(
                r["name"] + "\n(n=" + str(r["n"]) +
                ", SPC=" + str(r["spc"]) + ")",
                xy=(spc, v), xytext=(15, 10),
                textcoords="offset points",
                fontsize=9, color=COLS[i],
                fontweight="bold")
        ax.axhline(0, color="gray", lw=1,
                   linestyle="--", alpha=0.5)
        ax.margins(y=0.15)  # headroom so top-point annotations don't clip the axes border
        ax.set_xlabel("Samples per Category (SPC)",
                      fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=10,
                     fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    plt.suptitle("Leakage Magnitude vs Dataset Density",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES_DIR, "03_spc_leakage.png"),
        dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved: 03_spc_leakage.png")


# ── Figure 04: Temporal Leakage with bootstrap CIs ─────────────────────────
def _fig04_temporal(results: list[dict]) -> None:
    """Grouped bar chart of temporal ΔR² (expanding-window CV) with 95 % bootstrap CIs."""
    # EWCV deltas and independent-bootstrap CIs from this run's temp_stats
    # (run_diagnostics._run_temporal_analysis). No fallback: a missing dataset is
    # an error, not a reason to plot stale constants.
    temporal_ewcv = {r["name"]: {m: r["temp_stats"][m]["delta"]
                                 for m in ("GB", "RF", "ANN")} for r in results}
    temporal_ci = {r["name"]: {m: (r["temp_stats"][m]["ci_lo"], r["temp_stats"][m]["ci_hi"])
                               for m in ("GB", "RF", "ANN")} for r in results}

    fig, ax = plt.subplots(figsize=(13, 7))
    ds2  = [r["name"] for r in results]
    x2   = np.arange(len(results))
    w2   = 0.25

    for i, (nm, key, col) in enumerate([
        ("ANN",               "ANN", "#2E5FA3"),
        ("Gradient Boosting", "GB",  "#E87722"),
        ("Random Forest",     "RF",  "#2E8B57"),
    ]):
        vals   = [temporal_ewcv[ds][key] for ds in ds2]
        ci_los = [temporal_ci[ds][key][0] for ds in ds2]
        ci_his = [temporal_ci[ds][key][1] for ds in ds2]

        xpos  = x2 + (i - 1) * w2
        ax.bar(xpos, vals, w2,
                       label=nm, color=col,
                       alpha=0.78)

        # CI error bars
        yerr_lo = [v - lo for v, lo in zip(vals, ci_los)]
        yerr_hi = [hi - v for v, hi in zip(vals, ci_his)]
        ax.errorbar(xpos, vals,
                    yerr=[yerr_lo, yerr_hi],
                    fmt="none",
                    color="black",
                    capsize=4,
                    linewidth=1.2,
                    capthick=1.2)

    ax.axhline(0, color="black", lw=1.5, linestyle="--")
    ax.axhline(0.01, color="red", lw=1.5,
               linestyle=":", alpha=0.7,
               label="$\\pm$0.01 reference")
    ax.axhline(-0.01, color="red", lw=1.5,
               linestyle=":", alpha=0.7)

    ax.set_xticks(x2)
    ax.set_xticklabels(ds2, fontsize=12)
    ax.set_ylabel(
        "Temporal $\\Delta R^2_{\\text{EWCV}}$"
        " (Random $-$ Time Split)",
        fontsize=11)
    ax.set_title(
        "Temporal Leakage Across Three Housing Markets\n"
        "(descriptive; error bars = 95% independent-bootstrap CI)\n"
        "$^\\dagger$ANN Melbourne (+{:.3f}) and Ames"
        " (+{:.3f}) reflect fold instability not"
        " genuine leakage".format(
            temporal_ewcv["Melbourne"]["ANN"],
            temporal_ewcv["Ames"]["ANN"]),
        fontsize=10, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES_DIR, "04_temporal.png"),
        dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved: 04_temporal.png")


# ── Figure 05: Actual vs Predicted ───────────────────────────────────────────
def _fig05_actual_vs_predicted(results: list[dict]) -> None:
    """Scatter plots of actual vs predicted log-price for Gradient Boosting."""
    n_plots = len(results)
    fig, axes = plt.subplots(1, n_plots,
                              figsize=(6 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        if len(r["yte"]) > 0:
            ax.scatter(r["yte"], r["p_gb_pred"],
                       alpha=0.15, color="#E87722",
                       s=6, rasterized=True)
            mn = float(r["yte"].min())
            mx = float(r["yte"].max())
            ax.plot([mn, mx], [mn, mx],
                    "r-", lw=2, label="Perfect")
        ax.set_title(
            r["name"] + " — Gradient Boosting\n"
            "$R^2$ = " + str(r["gb_r2"]),
            fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual log(Price)", fontsize=10)
        ax.set_ylabel("Predicted log(Price)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)
    plt.suptitle(
        "Actual vs Predicted Log-Price — "
        "Gradient Boosting (Leakage-Free)",
        fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES_DIR, "05_actual_vs_pred.png"),
        dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved: 05_actual_vs_pred.png")


def plot_feature_importance(input_csv, output_path):
    """Plot the top 10 Gradient Boosting feature importances per dataset.

    Parameters
    ----------
    input_csv : str or pathlib.Path
        ``feature_importance_summary.csv`` (dataset, fold, feature, importance).
    output_path : str or pathlib.Path
        PNG file to write.
    """
    df = pd.read_csv(input_csv)
    datasets = list(df["dataset"].drop_duplicates())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 6))
    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset, color in zip(axes, datasets, COLS):
        subset = df[df["dataset"] == dataset]
        ranked = (subset.groupby("feature", as_index=False)["importance"]
                  .mean()
                  .sort_values("importance", ascending=False)
                  .head(10)
                  .sort_values("importance"))
        ax.barh(ranked["feature"], ranked["importance"],
                color=color, alpha=0.85)
        ax.set_xlabel("Mean importance")
        ax.set_ylabel("Feature")
        ax.set_title(dataset, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Gradient Boosting feature importance by dataset",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.fspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved:", os.path.basename(os.fspath(output_path)))


def plot_ann_seed_stability(input_csv, output_path):
    """Plot per-seed ANN best validation loss and test R^2, marking converged seeds.

    Parameters
    ----------
    input_csv : str or pathlib.Path
        ``ann_seed_stability.csv``.
    output_path : str or pathlib.Path
        PNG file to write.
    """
    df = pd.read_csv(input_csv)
    datasets = list(df["dataset"].drop_duplicates())
    fig, axes = plt.subplots(len(datasets), 1,
                             figsize=(12, 4 * len(datasets)),
                             sharex=False)
    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset, color in zip(axes, datasets, cycle(COLS)):
        subset = df[df["dataset"] == dataset].sort_values("seed")
        conv = subset["converged"].astype(str).str.lower().isin(
            ["true", "1", "yes"])
        ax2 = ax.twinx()

        ax.plot(subset["seed"], subset["best_val_loss"],
                color=color, linewidth=1.5, alpha=0.55,
                label="Best validation loss")
        ax.scatter(subset.loc[conv, "seed"],
                   subset.loc[conv, "best_val_loss"],
                   color=color, edgecolor="white", s=70,
                   label="Converged")
        ax.scatter(subset.loc[~conv, "seed"],
                   subset.loc[~conv, "best_val_loss"],
                   facecolor="white", edgecolor=color, marker="x", s=80,
                   label="Excluded")

        ax2.plot(subset["seed"], subset["test_r2"],
                 color="#444444", linestyle="--", linewidth=1.3,
                 label="Test $R^2$")
        ax2.scatter(subset["seed"], subset["test_r2"],
                    color="#444444", s=35, alpha=0.75)

        ax.set_title(dataset, fontsize=11, fontweight="bold")
        ax.set_xlabel("Seed")
        ax.set_ylabel("Best validation loss")
        ax2.set_ylabel("Test $R^2$")
        ax.grid(axis="y", alpha=0.3)

        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2,
                  fontsize=8, loc="best")

    fig.suptitle("ANN seed-level stability", fontsize=13,
                 fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(os.fspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved:", os.path.basename(os.fspath(output_path)))


def plot_ann_threshold_sweep(input_csv, output_path):
    """Plot the Ames ANN Delta R^2 against the convergence threshold, with converged-seed counts on a second axis.

    Parameters
    ----------
    input_csv : str or pathlib.Path
        ``ann_ames_threshold_sweep.csv``.
    output_path : str or pathlib.Path
        PNG file to write.
    """
    df = pd.read_csv(input_csv).sort_values("threshold")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax2 = ax.twinx()

    ax.plot(df["threshold"], df["delta_r2"],
            color=COLS[0], marker="o", linewidth=2, markersize=7,
            label="$\\Delta R^2$ (leaky $-$ clean)")
    ax.axhline(0, color="black", lw=1, linestyle="--")
    ax.set_xlabel("Convergence threshold (val_loss)")
    ax.set_ylabel("$\\Delta R^2$", color=COLS[0])

    ax2.plot(df["threshold"], df["n_converged_clean"],
             color=COLS[1], linestyle=":", marker="s", markersize=6,
             label="Converged seeds (clean)")
    ax2.plot(df["threshold"], df["n_converged_leaky"],
             color=COLS[2], linestyle=":", marker="^", markersize=6,
             label="Converged seeds (leaky)")
    ax2.set_ylabel("Converged seeds / 15")
    ax2.set_ylim(0, 16)

    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=9, loc="best")
    ax.set_title("Ames ANN $\\Delta R^2$ Sensitivity to\n"
                 "Convergence Threshold",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.fspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved:", os.path.basename(os.fspath(output_path)))


def plot_cv_confound(delta_cv, output_path):
    """Bar plot of the coefficient-of-variation confound diagnostic.

    Parameters
    ----------
    delta_cv : dict
        Dataset -> coefficient of variation of log price in the random test
        set minus that of the chronological test set
        (``run_diagnostics._cv_confound``).
    output_path : str or pathlib.Path
        PNG file to write.
    """
    names = list(delta_cv.keys())
    vals  = [delta_cv[n] for n in names]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhspan(-0.01, 0.01, color="gray", alpha=0.15,
               label="Negligible band ($\\pm$0.01)")
    ax.bar(names, vals, color=COLS[:len(names)], alpha=0.85,
           edgecolor="white", width=0.5)
    ax.axhline(0, color="black", lw=1)
    ax.set_ylim(-0.02, 0.02)
    ax.set_ylabel("$\\Delta$CV (random $-$ chronological test set)")
    ax.set_title("Coefficient-of-Variation Confound Diagnostic\n"
                 "All Datasets Within Negligible Range",
                 fontsize=12, fontweight="bold")
    for i, v in enumerate(vals):
        ax.text(i, v + (0.0008 if v >= 0 else -0.0014),
                str(round(v, 4)), ha="center", fontsize=9,
                fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.fspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved:", os.path.basename(os.fspath(output_path)))


def plot_tree_boundary_diagnostic(input_csv, output_path):
    """Plot how often target-encoding shifts cross tree split thresholds and change leaves.

    Parameters
    ----------
    input_csv : str or pathlib.Path
        ``tree_boundary_diagnostic.csv``.
    output_path : str or pathlib.Path
        PNG file to write.
    """
    df = pd.read_csv(input_csv)
    df = df.sort_values(["dataset", "model", "encoded_feature"])
    labels = [
        "{}\n{} {}".format(
            row["dataset"].replace("King County", "KC"),
            row["model"],
            row["encoded_feature"].replace("_enc", ""))
        for _, row in df.iterrows()
    ]
    x = np.arange(len(df))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].bar(
        x,
        df["leaf_change_rate"],
        color=COLS[0],
        alpha=0.85,
        edgecolor="white",
        width=0.55)
    axes[0].set_ylabel("Leaf-change rate")
    axes[0].set_ylim(0, max(0.05, df["leaf_change_rate"].max() * 1.25))
    axes[0].set_title("Decision Path Sensitivity",
                      fontsize=11, fontweight="bold")

    axes[1].bar(
        x,
        df["p95_abs_pred_shift"],
        color=COLS[1],
        alpha=0.85,
        edgecolor="white",
        width=0.55)
    axes[1].set_ylabel("95th percentile |prediction shift|")
    axes[1].set_ylim(0, max(0.001, df["p95_abs_pred_shift"].max() * 1.25))
    axes[1].set_title("Prediction Sensitivity",
                      fontsize=11, fontweight="bold")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Tree Boundary Diagnostic for Target-Encoding Perturbations",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.fspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved:", os.path.basename(os.fspath(output_path)))


def plot_market_regime_splits(dataset_frames, output_path):
    """Plot median log price over time with the 60% and 80% chronological split boundaries.

    Parameters
    ----------
    dataset_frames : dict
        Dataset -> date-sorted frame with ``Date`` and log ``Price``.
    output_path : str or pathlib.Path
        PNG file to write.
    """
    fig, axes = plt.subplots(len(dataset_frames), 1,
                             figsize=(12, 4 * len(dataset_frames)),
                             sharex=False)
    if len(dataset_frames) == 1:
        axes = [axes]

    for ax, item, color in zip(axes, dataset_frames, COLS):
        if isinstance(item, dict):
            name = item["name"]
            df = item["frame"].copy()
            date_col = item.get("date_col", "Date")
        else:
            name, df, date_col = item
            df = df.copy()

        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        n = len(df)
        train_end = df.loc[int(n * 0.60), date_col]
        val_end = df.loc[int(n * 0.80), date_col]
        series = (df.set_index(date_col)["Price"]
                  .resample("MS")
                  .median()
                  .dropna())

        ax.plot(series.index, series.values, color=color,
                linewidth=1.8)
        ax.axvline(train_end, color="black", linestyle="--",
                   linewidth=1.2)
        ax.axvline(val_end, color="black", linestyle=":",
                   linewidth=1.2)
        ax.axvspan(series.index.min(), train_end,
                   color=color, alpha=0.08)
        ax.axvspan(train_end, val_end,
                   color="#BBBBBB", alpha=0.14)
        ax.axvspan(val_end, series.index.max(),
                   color="#E87722", alpha=0.08)

        y_top = series.max()
        ax.text(series.index.min(), y_top, "Train",
                va="top", ha="left", fontsize=9)
        ax.text(train_end, y_top, "Validation",
                va="top", ha="left", fontsize=9)
        ax.text(val_end, y_top, "Test",
                va="top", ha="left", fontsize=9)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_ylabel("Median log-price")
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Sale date")
    fig.suptitle("Median log-price over time with chronological splits",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.fspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()
    print("Saved:", os.path.basename(os.fspath(output_path)))


# ── Public entry point ───────────────────────────────────────────────────────
def generate_all_figures(results: list[dict],
                         temporal_stats=None) -> None:
    """Generate all paper figures from experiment results.

    Parameters
    ----------
    results : list[dict]
        Per-dataset result dicts as produced by the main experiment
        (``run_main_experiment``). Each dict must contain keys such as
        ``"name"``, ``"d_gb"``, ``"cv_gb_mu"``, ``"spc"``, ``"yte"``,
        ``"p_gb_pred"``, etc.
    temporal_stats : dict, optional
        ``{name: {model: stats}}`` from ``run_diagnostics._run_temporal_analysis``;
        required by figures 03 and 04.

    Returns
    -------
    None
        Writes 01-05 PNG files to ``FIGURES_DIR``.
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # If temporal_stats were provided, inject them into each result
    if temporal_stats is not None:
        if isinstance(temporal_stats, dict):
            # run_diagnostics._run_temporal_analysis returns {name: {model: stats}}
            # and attaches it to its own restored copy of results, not this
            # one; attach it here so figures 03 and 04 use it.
            for r in results:
                if r["name"] in temporal_stats:
                    r["temp_stats"] = temporal_stats[r["name"]]

    _fig01_preprocessing(results)
    _fig02_cv_performance(results)
    _fig03_spc_leakage(results)
    _fig04_temporal(results)
    _fig05_actual_vs_predicted(results)

    print("\nAll figures saved to:", FIGURES_DIR)
