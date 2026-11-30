"""Corrected significance test, confidence intervals and TOST for the six GB/RF leakage contrasts.

For each dataset and model: the corrected resampled t-test of Nadeau & Bengio
(2003) with df = 9 (Bouckaert & Frank 2004), its 90% and 95% intervals, and
the TOST (Schuirmann 1987; Lakens 2017) at bounds 0.005, 0.01 and 0.015, all
from one corrected standard error with the ratio n_test/n_train = 1/9 exactly.
The uncorrected paired p is kept for comparison. No model is trained. The
script asserts agreement with ``tost_sweep.csv`` (which uses last-fold sizes,
so the SE may differ by less than 1%).

Reads: code/outputs/checkpoint_results.csv, code/outputs/tost_sweep.csv.
Writes: code/outputs/corrected_inference.csv.

Usage (from the repository root):  python -m code.corrected_inference
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from code.config import CHECKPOINT_PATH, N_SPLITS  # noqa: E402
from code.statistics import nb_corrected_summary  # noqa: E402

OUT = CHECKPOINT_PATH.parent / "corrected_inference.csv"
BOUNDS = (0.005, 0.01, 0.015)


def build_rows(ckpt):
    """One row per dataset and model from the persisted fold arrays.

    Parameters
    ----------
    ckpt : pandas.DataFrame
        ``checkpoint_results.csv``.

    Returns
    -------
    pandas.DataFrame
        Unrounded delta, se_nb, df, t_nb, p_nb, p_uncorrected, 90%/95% CI,
        and t_lower, t_upper, p_tost, equiv per bound.
    """
    rows = []
    for _, r in ckpt.iterrows():
        for m, lf_c, lk_c in (("GB", "cv_gb_folds", "cv_gb_lk_folds"),
                              ("RF", "cv_rf_folds", "cv_rf_lk_folds")):
            lf = np.array(ast.literal_eval(r[lf_c]))
            lk = np.array(ast.literal_eval(r[lk_c]))
            s = nb_corrected_summary(lk - lf, N_SPLITS - 1, 1, BOUNDS)
            row = {"dataset": r["Dataset"], "model": m, "delta": s["delta"],
                   "se_nb": s["se"], "df": s["df"], "t_nb": s["t_nb"], "p_nb": s["p_nb"],
                   "p_uncorrected": float(stats.ttest_rel(lk, lf).pvalue),
                   "ci90_lo": s["ci90_lo"], "ci90_hi": s["ci90_hi"],
                   "ci95_lo": s["ci95_lo"], "ci95_hi": s["ci95_hi"]}
            for b, v in s["tost"].items():
                row.update({f"t_lower_{b}": v["t_lower"], f"t_upper_{b}": v["t_upper"],
                            f"p_tost_{b}": v["p_tost"], f"equiv_{b}": v["equivalent"]})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    """Build the table, check it against ``tost_sweep.csv`` and write it."""
    df = build_rows(pd.read_csv(CHECKPOINT_PATH))
    ref = pd.read_csv(CHECKPOINT_PATH.parent / "tost_sweep.csv")
    for _, r in df.iterrows():  # consistency with the existing TOST table
        q = ref[(ref.dataset == r.dataset) & (ref.model == r.model) & (ref.bound == 0.01)].iloc[0]
        # same estimand as tost_sweep.csv: delta equal (4 dp), SE within the 1/9-vs-actual-fold-size gap (<1%)
        assert abs(q.delta - r.delta) < 6e-5 and abs(q.se - r.se_nb) <= max(6e-5, 0.01 * r.se_nb), r.dataset
        assert bool(q.is_equivalent) == bool(r["equiv_0.01"]), r.dataset
    df.to_csv(OUT, index=False)
    print(df[["dataset", "model", "delta", "se_nb", "t_nb", "p_nb", "p_uncorrected",
              "ci90_lo", "ci90_hi", "p_tost_0.01", "equiv_0.01"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
