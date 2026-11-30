#!/usr/bin/env python3
"""Per-property dollar translation of the GB preprocessing-leakage delta.

shift = median_price * SD(log price) * (sqrt(1 - R2) - sqrt(1 - (R2 + dR2)))
with R2 = GB leakage-free holdout R^2 and dR2 = GB paired-CV mean difference:
the change in log-scale RMSE implied by the R^2 change, times the median price.
The 10% column is a reference scale only.

Reads: data/*.csv, code/outputs/checkpoint_results.csv.
Writes: code/outputs/dollar_shift.csv.

Usage (from the repository root):  python -m code.dollar_shift
"""

import ast

import numpy as np
import pandas as pd

from .config import OUTPUT_DIR
from .data import load_ames, load_kc, load_melb

LOADERS = {"Melbourne": load_melb, "Ames": load_ames, "King County": load_kc}


def main():
    """Compute the dollar shift per dataset and write the CSV."""
    ck = pd.read_csv(OUTPUT_DIR / "checkpoint_results.csv").set_index("Dataset")
    rows = []
    for name, loader in LOADERS.items():
        logp = loader()[0]["Price"]
        r2 = float(ck.loc[name, "GB_R2"])
        d = float(np.mean(np.array(ast.literal_eval(ck.loc[name, "cv_gb_lk_folds"]))
                          - np.array(ast.literal_eval(ck.loc[name, "cv_gb_folds"]))))
        med, sd = float(np.exp(logp.median())), float(logp.std())
        shift = med * sd * (np.sqrt(1 - r2) - np.sqrt(1 - (r2 + d)))
        rows.append({"dataset": name, "median_price": round(med), "sd_log_price": round(sd, 3),
                     "gb_r2": r2, "gb_delta": round(d, 5), "shift": round(shift),
                     "iaao_10pct": round(0.10 * med)})
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "dollar_shift.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
