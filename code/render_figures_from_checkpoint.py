#!/usr/bin/env python3
"""Render the effect, CV-performance and samples-per-category figures from the checkpoint.

Calls the figure functions of ``figures.py`` (no TensorFlow needed) on the
stored outputs; ``run_diagnostics.py`` draws the same figures but imports
TensorFlow. The paper uses 03_spc_leakage.png from this script; the CV figure
in the paper is the corrected version from ``render_effect_and_cv_figures.py``.

Reads: code/outputs/checkpoint_results.csv, code/outputs/temporal_stats.csv.
Writes: code/outputs/figures/01_preprocessing.png, 02_cv_performance.png,
03_spc_leakage.png.

Usage (from the repository root):  python -m code.render_figures_from_checkpoint
"""

import ast
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from code.config import OUTPUT_DIR  # noqa: E402
from code.figures import (  # noqa: E402
    FIGURES_DIR, _fig01_preprocessing, _fig02_cv_performance, _fig03_spc_leakage,
)


def _parse_list(s):
    try:
        return [float(x) for x in str(s).strip("[]").split(",")]
    except Exception:
        return []


def main():
    """Rebuild the result dicts from the checkpoint and draw the three figures."""
    ckpt = pd.read_csv(OUTPUT_DIR / "checkpoint_results.csv")
    temporal = pd.read_csv(OUTPUT_DIR / "temporal_stats.csv")
    results = []
    for _, row in ckpt.iterrows():
        results.append({
            "name":     row["Dataset"],
            "n":        int(row["N"]),
            "spc":      float(row["SPC"]),
            "d_gb":     float(row["Delta_GB"]),
            "d_rf":     float(row["Delta_RF"]),
            "d_ann":    float(row["Delta_ANN"]),
            "p_gb":     float(row["p_GB"]),
            "p_rf":     float(row["p_RF"]),
            "p_ann":    float(row["p_ANN"]),
            "cv_gb":    _parse_list(row["cv_gb_folds"]),
            "cv_rf":    _parse_list(row["cv_rf_folds"]),
            "cv_ann":   _parse_list(row["cv_ann_folds"]),
            "cv_gb_lk": _parse_list(row["cv_gb_lk_folds"]),
            "cv_rf_lk": _parse_list(row["cv_rf_lk_folds"]),
            **{f"cv_{m}_{k}": float(v) for m in ("gb", "rf", "ann")
               for k, v in zip(("mu", "sig"), row[f"CV_{m.upper()}"].split("+-"))},
            "temp_stats": {
                t["Model"]: {"delta": t["Delta_R2"], "ci_lo": t["CI_Lo"], "ci_hi": t["CI_Hi"]}
                for _, t in temporal[temporal["Dataset"] == row["Dataset"]].iterrows()},
        })

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _fig01_preprocessing(results)
    _fig02_cv_performance(results)
    _fig03_spc_leakage(results)


if __name__ == "__main__":
    main()
