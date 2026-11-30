"""Corrected p-values for the secondary paired comparisons (Arms 3 and 4, GB versus ANN).

Applies ``statistics.nb_corrected_summary`` (Nadeau & Bengio 2003, ratio 1/9
exactly, as ``corrected_inference.py``) to the persisted per-fold scores of
Arm 3, Arm 4 and the GB-versus-ANN comparison shown in the supplementary CV
figure. No model is trained. Comparisons without persisted paired folds (the
robustness protocols) are not covered.

Reads: code/outputs/checkpoint_results.csv.
Writes: code/outputs/secondary_corrected_inference.csv.

Usage (from the repository root):  python -m code.secondary_corrected_inference
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from code.config import CHECKPOINT_PATH, N_SPLITS  # noqa: E402
from code.statistics import nb_corrected_summary  # noqa: E402

OUT = CHECKPOINT_PATH.parent / "secondary_corrected_inference.csv"
ZERO = 1e-9  # Arm 4 RF "zero" deltas are ~1e-15 float noise; t-test undefined there


def _row(table, dataset, model, diffs, p_reported):
    d = np.asarray(diffs, dtype=float)
    row = {"table": table, "dataset": dataset, "model": model, "p_reported": p_reported,
           "delta": float(d.mean()), "n_folds": len(d)}
    if np.abs(d).max() < ZERO:  # every fold identical: test undefined, reported as "---"
        return {**row, "p_uncorrected": np.nan, "p_nb": np.nan, "se_nb": np.nan,
                "ci90_lo": np.nan, "ci90_hi": np.nan, "note": "all fold deltas zero; p undefined"}
    s = nb_corrected_summary(d, N_SPLITS - 1, 1, ())
    return {**row, "p_uncorrected": float(stats.ttest_1samp(d, 0.0).pvalue), "p_nb": s["p_nb"],
            "se_nb": s["se"], "ci90_lo": s["ci90_lo"], "ci90_hi": s["ci90_hi"], "note": ""}


def build_rows(ckpt):
    """One row per dataset, comparison and model.

    Parameters
    ----------
    ckpt : pandas.DataFrame
        ``checkpoint_results.csv``.

    Returns
    -------
    pandas.DataFrame
        table, dataset, model, p_reported (the uncorrected p stored in the
        checkpoint), delta, n_folds, p_uncorrected, p_nb, se_nb, 90% CI, note.
        Comparisons whose fold differences are all zero get NaN statistics.
    """
    rows = []
    for _, r in ckpt.iterrows():
        for tab, col, pre in (("Arm3", "Arm3_cv_folds", "Arm3_p_"), ("Arm4", "Arm4_cv_folds", "Arm4_p_")):
            f = json.loads(r[col])
            for m in ("gb", "rf", "ann"):
                d = np.array(f[m]["leaky"]) - np.array(f[m]["clean"])
                p = r[pre + m.upper()]
                rows.append(_row(tab, r["Dataset"], m.upper(), d, None if pd.isna(p) else float(p)))
        # GB vs ANN, leakage-free CV (supp. CV figure annotation); diff = GB - ANN
        gb, ann = (np.array(ast.literal_eval(r[c])) for c in ("cv_gb_folds", "cv_ann_folds"))
        rows.append(_row("GBvANN", r["Dataset"], "GB-ANN", gb - ann, None))
    return pd.DataFrame(rows)


def main():
    """Build the table and write it."""
    df = build_rows(pd.read_csv(CHECKPOINT_PATH))
    df.to_csv(OUT, index=False)
    print(df.drop(columns=["n_folds", "note"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
