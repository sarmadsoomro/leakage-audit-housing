"""Tests for secondary_corrected_inference against the persisted checkpoint and corrected_inference.csv."""
import ast

import pandas as pd

from code.config import CHECKPOINT_PATH
from code.secondary_corrected_inference import _row, build_rows

CK = pd.read_csv(CHECKPOINT_PATH)


def test_reproduces_melbourne_gb_cell():
    """Melbourne GB: uncorrected p = 0.032 and the corrected p of corrected_inference.csv (0.1148)."""
    r = CK[CK.Dataset == "Melbourne"].iloc[0]
    d = [a - b for a, b in zip(ast.literal_eval(r["cv_gb_lk_folds"]), ast.literal_eval(r["cv_gb_folds"]))]
    main_cell = pd.read_csv(CHECKPOINT_PATH.parent / "corrected_inference.csv").query("dataset=='Melbourne' and model=='GB'").iloc[0]
    row = _row("main", "Melbourne", "GB", d, 0.032)
    assert abs(row["p_uncorrected"] - 0.0319) < 5e-5 and abs(row["p_nb"] - main_cell.p_nb) < 1e-12


def test_arm_uncorrected_matches_reported_and_zero_arm_undefined():
    df = build_rows(CK)
    arm = df[df.p_reported.notna()]
    assert len(arm) == 12 and (arm.p_uncorrected - arm.p_reported).abs().max() < 5e-5
    assert (arm.p_nb > arm.p_uncorrected).all()
    z = df[(df.table == "Arm4") & (df.dataset != "King County")]
    assert len(z) == 6 and z.p_nb.isna().all()
