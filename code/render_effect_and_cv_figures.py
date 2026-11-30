#!/usr/bin/env python3
"""Render the leakage-effect bar chart and the CV-performance figure from stored outputs.

01_preprocessing_effects.png: Delta R^2 per model and dataset with bootstrap
CIs, one panel per model (independent y-scales), values printed above each
bar, no significance markers.
02_cv_performance_corrected.png: 10-fold CV R^2 per model; the GB-versus-ANN
annotation uses the corrected p (Nadeau & Bengio 2003) from
``secondary_corrected_inference.csv``.
No model is trained.

Reads: code/outputs/checkpoint_results.csv,
code/outputs/secondary_corrected_inference.csv.
Writes: images/01_preprocessing_effects.png, images/02_cv_performance_corrected.png.

Usage (from the repository root):  python -m code.render_effect_and_cv_figures
"""
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from code.config import OUTPUT_DIR  # noqa: E402
from code.figures import _fig01_preprocessing, _fig02_cv_performance  # noqa: E402
from code.render_figures_from_checkpoint import _parse_list  # noqa: E402

OUT = PROJECT_DIR / "images"


def load_results():
    """Per-dataset result dicts, in the shape ``figures.py`` expects, from the checkpoint.

    Returns
    -------
    list of dict
        One dict per dataset with point estimates, p-values and fold arrays.
    """
    ckpt = pd.read_csv(OUTPUT_DIR / "checkpoint_results.csv")
    res = []
    for _, row in ckpt.iterrows():
        res.append({
            "name": row["Dataset"], "n": int(row["N"]), "spc": float(row["SPC"]),
            "d_gb": float(row["Delta_GB"]), "d_rf": float(row["Delta_RF"]),
            "d_ann": float(row["Delta_ANN"]),
            "p_gb": float(row["p_GB"]), "p_rf": float(row["p_RF"]), "p_ann": float(row["p_ANN"]),
            "cv_gb": _parse_list(row["cv_gb_folds"]), "cv_rf": _parse_list(row["cv_rf_folds"]),
            "cv_ann": _parse_list(row["cv_ann_folds"]),
            "cv_gb_lk": _parse_list(row["cv_gb_lk_folds"]), "cv_rf_lk": _parse_list(row["cv_rf_lk_folds"]),
            **{f"cv_{m}_{k}": float(v) for m in ("gb", "rf", "ann")
               for k, v in zip(("mu", "sig"), row[f"CV_{m.upper()}"].split("+-"))},
        })
    return res


def main():
    """Render both figures into ``images/``."""
    OUT.mkdir(parents=True, exist_ok=True)
    res = load_results()
    _fig01_preprocessing(res, out_dir=OUT, out_name="01_preprocessing_effects.png", revised=True)
    secondary = pd.read_csv(OUTPUT_DIR / "secondary_corrected_inference.csv")
    g = secondary[secondary["table"] == "GBvANN"].set_index("dataset")["p_nb"].to_dict()
    _fig02_cv_performance(res, out_dir=OUT, out_name="02_cv_performance_corrected.png", p_override=g)


if __name__ == "__main__":
    main()
