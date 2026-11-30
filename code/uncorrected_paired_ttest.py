#!/usr/bin/env python3
"""Uncorrected paired t-test and Cohen's d_z for the six GB/RF leakage contrasts.

``scipy.stats.ttest_rel`` on (leaky fold scores, leakage-free fold scores),
df = 9, from the persisted fold arrays. The test ignores the dependence
between CV folds; the paper's inference uses the corrected test in
``corrected_inference.py``, and this output is kept for comparison only.
Cohen's d_z = t / sqrt(n), which equals mean(diff) / sd(diff, ddof=1).

Reads: code/outputs/checkpoint_results.csv.
Writes: code/outputs/uncorrected_paired_ttest.csv.

Usage (from the repository root):  python -m code.uncorrected_paired_ttest
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CHECKPOINT_PATH = Path(__file__).resolve().parent / "outputs" / "checkpoint_results.csv"


def main():
    """Compute t, p and d_z for each dataset and model and write the CSV."""
    ckpt = pd.read_csv(CHECKPOINT_PATH)
    rows = []
    for _, row in ckpt.iterrows():
        name = row["Dataset"]
        for model in ("gb", "rf"):
            lf = np.array(ast.literal_eval(row[f"cv_{model}_folds"]))
            lk = np.array(ast.literal_eval(row[f"cv_{model}_lk_folds"]))
            n = len(lf)
            t, p = stats.ttest_rel(lk, lf)
            dz = float(t) / np.sqrt(n)
            rows.append({
                "dataset": name, "model": model.upper(),
                "t": round(float(t), 4), "p": round(float(p), 4),
                "dz": round(dz, 4),
            })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))

    max_dz_row = out.loc[out["dz"].abs().idxmax()]
    min_p_row = out.loc[out["p"].idxmin()]
    print(f"\nmax |d_z| = {abs(max_dz_row['dz']):.4f} "
          f"({max_dz_row['dataset']} {max_dz_row['model']})")
    print(f"min p (GB/RF, six cells) = {min_p_row['p']:.4f} "
          f"({min_p_row['dataset']} {min_p_row['model']})")

    out_path = CHECKPOINT_PATH.parent / "uncorrected_paired_ttest.csv"
    out.to_csv(out_path, index=False)
    print(f"\nPersisted -> {out_path}")


def _demo():
    """Regression check: the six p-values, rounded to 3 decimals, equal the reference values below."""
    published_p = {
        ("Melbourne", "GB"): 0.032, ("Melbourne", "RF"): 0.037,
        ("Ames", "GB"): 0.732, ("Ames", "RF"): 0.024,
        ("King County", "GB"): 0.111, ("King County", "RF"): 0.316,
    }
    ckpt = pd.read_csv(CHECKPOINT_PATH)
    for _, row in ckpt.iterrows():
        for model in ("gb", "rf"):
            lf = np.array(ast.literal_eval(row[f"cv_{model}_folds"]))
            lk = np.array(ast.literal_eval(row[f"cv_{model}_lk_folds"]))
            _, p = stats.ttest_rel(lk, lf)
            key = (row["Dataset"], model.upper())
            assert abs(round(p, 3) - published_p[key]) < 1e-9, (
                f"{key} p no longer matches the reference value "
                f"({p:.4f} rounds to {round(p, 3)}, reference "
                f"{published_p[key]}); the fold arrays have changed.")
    print("demo: all six GB/RF p-values match the reference values. OK.")


if __name__ == "__main__":
    _demo()
    main()
