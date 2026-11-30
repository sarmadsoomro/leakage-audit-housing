"""Canonical CV fold assignments: KFold(n_splits=10, shuffle=True, random_state=42).

The folds are a pure function of the row count of each dataset's cleaned frame
(the loaders in data.py), taken in that frame's row order.
Reads: code/outputs/checkpoint_results.csv (row counts and per-fold R^2
arrays), folds/*.csv, and optionally data/*.csv.
Writes (--write): folds/fold_assignments_<dataset>.csv (row_position, fold).

Usage (from the repository root):
    python -m code.folds_regenerate --write   # (re)write folds/*.csv
    python -m code.folds_regenerate --check   # regenerate and compare; exit 1 on mismatch
--check also compares n with the loaders if data/*.csv are present (they are
not shipped; see data/README.md).
"""
import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import BASE_DIR, CHECKPOINT_PATH, N_SPLITS, SEED

FOLD_DIR = BASE_DIR / "folds"


def regenerate(n):
    """Fold index of each row position for ``KFold(N_SPLITS, shuffle=True, random_state=SEED)``.

    Parameters
    ----------
    n : int
        Number of rows.

    Returns
    -------
    numpy.ndarray of int16
        Fold index (0 to N_SPLITS - 1) per row position.
    """
    fold = np.empty(n, dtype=np.int16)
    for i, (_, va) in enumerate(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(np.arange(n))):
        fold[va] = i
    return fold


def _path(name):
    return FOLD_DIR / f"fold_assignments_{name.replace(' ', '_')}.csv"


def main():
    """Write and/or check the fold-assignment files; exit status 1 on any mismatch."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ck = pd.read_csv(CHECKPOINT_PATH)
    bad = 0
    for _, r in ck.iterrows():
        name, n = r["Dataset"], int(r["N"])
        fold = regenerate(n)
        if a.write:
            FOLD_DIR.mkdir(exist_ok=True)
            pd.DataFrame({"row_position": np.arange(n), "fold": fold}).to_csv(_path(name), index=False)
            print(f"wrote {_path(name).name} n={n}")
        if a.check:
            p = pd.read_csv(_path(name))
            ok = len(p) == n and np.array_equal(p["fold"].to_numpy(), fold)
            ok &= all(len(ast.literal_eval(r[c])) == N_SPLITS for c in ("cv_gb_folds", "cv_rf_folds", "cv_gb_lk_folds", "cv_rf_lk_folds"))
            print(f"{name}: n={n} sizes={np.bincount(fold).tolist()} regenerated==persisted: {ok}")
            bad += not ok
    if a.check:
        try:  # optional: loader row count == N (needs the raw data)
            from .data import load_ames, load_kc, load_melb
            for f, name in ((load_melb, "Melbourne"), (load_ames, "Ames"), (load_kc, "King County")):
                m = int(f()[3]["n"]); n = int(ck.loc[ck.Dataset == name, "N"].iloc[0])
                print(f"loader rows {name}: {m} == N {n}: {m == n}"); bad += m != n
        except FileNotFoundError as e:
            print("raw data not present; loader row-count check skipped:", e)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
