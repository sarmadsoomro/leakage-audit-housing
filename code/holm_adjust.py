"""Holm (1979) step-down adjustment of the corrected p-values across the six GB/RF cells.

Adjusts the main contrast's corrected p (``corrected_inference.csv``) and the
out-of-fold contrast (b) p (``oof_te_sensitivity_summary.csv``) separately,
each over the six dataset-model cells. Trains nothing.

Reads: code/outputs/corrected_inference.csv,
code/outputs/oof_te_sensitivity_summary.csv.
Writes: code/outputs/holm_adjusted_pvalues.csv.

Usage (from the repository root):  python -m code.holm_adjust
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs"


def holm(p):
    """Holm (1979) adjusted p-values.

    Parameters
    ----------
    p : array_like
        Unadjusted p-values.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values in the input order, capped at 1, monotone in the
        sorted order.
    """
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    """Merge the two inputs, adjust both p-value columns and write the CSV."""
    main_cells = pd.read_csv(OUT / "corrected_inference.csv")
    oof_cells = pd.read_csv(OUT / "oof_te_sensitivity_summary.csv")
    key = ["dataset", "model"]
    d = main_cells[key + ["delta", "p_nb", "ci90_lo", "ci90_hi"]].rename(
        columns={"delta": "headline_delta", "p_nb": "headline_p_nb", "ci90_lo": "headline_ci90_lo", "ci90_hi": "headline_ci90_hi"})
    d = d.merge(oof_cells[key + ["a_oof_te_sensitivity", "a_ci90_lo", "a_ci90_hi", "b_delta_oof", "b_p_nb", "b_ci90_lo", "b_ci90_hi"]], on=key)
    d["headline_p_holm"] = holm(d["headline_p_nb"])
    d["b_p_holm"] = holm(d["b_p_nb"])
    d.to_csv(OUT / "holm_adjusted_pvalues.csv", index=False)
    print(d.round(5).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
