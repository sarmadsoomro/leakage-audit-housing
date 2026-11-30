"""Run only Arms 3 and 4 (derived variable, feature selection) and update their checkpoint columns.

``run_main_experiment`` runs the two arms as part of the full pipeline; this
script runs just them, so the arms can be reproduced without retraining
everything else (and without the run-to-run drift of the ANN).
Reads: data/*.csv, code/outputs/checkpoint_results.csv.
Writes: the Arm3_* and Arm4_* columns of code/outputs/checkpoint_results.csv.

Usage (from the repository root):  python -m code.run_arms_3_4
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .config import CHECKPOINT_PATH, GROUP_COL
from .data import load_melb, load_ames, load_kc
from .leakage_arms import run_derived_variable_arm, run_feature_selection_arm
from .run_main_experiment import arm_columns


def _job(loader, arm):
    df, dc, ec, meta = loader()
    df_nd = df.drop(columns=[dc]) if dc and dc in df.columns else df
    if arm == 3:
        return meta["name"], 3, run_derived_variable_arm(
            df_nd, ec, meta, group_col=GROUP_COL[meta["name"]])
    return meta["name"], 4, run_feature_selection_arm(df_nd, ec, meta)


def main():
    """Run both arms for all datasets in parallel and update the checkpoint."""
    jobs = [(ld, a) for ld in (load_melb, load_ames, load_kc) for a in (3, 4)]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        res = list(ex.map(_job, *zip(*jobs)))
    arms = {(n, a): r for n, a, r in res}
    ckpt = pd.read_csv(CHECKPOINT_PATH)
    for i, name in enumerate(ckpt["Dataset"]):
        for col, val in arm_columns(arms[(name, 3)], arms[(name, 4)]).items():
            if col not in ckpt.columns:
                ckpt[col] = None
            ckpt.at[i, col] = val
    ckpt.to_csv(CHECKPOINT_PATH, index=False)
    print(ckpt.filter(regex="Dataset|Arm[34]_(Delta|p)|same").T.to_string())


if __name__ == "__main__":
    main()
