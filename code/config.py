"""Shared constants and path configuration.

Every path in the package is derived from this file's location, so scripts
work from any working directory. Reads nothing; writes nothing.
"""

from pathlib import Path

# ── Directory layout ──────────────────────────────────────────────────────────
CODE_DIR   = Path(__file__).resolve().parent          # code/
BASE_DIR   = CODE_DIR.parent                          # repository root
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = CODE_DIR / "outputs"

# ── File paths ────────────────────────────────────────────────────────────────
CHECKPOINT_PATH    = OUTPUT_DIR / "checkpoint_results.csv"
TEMPORAL_STATS_PATH = OUTPUT_DIR / "temporal_stats.csv"

# ── Experiment constants ──────────────────────────────────────────────────────
SEED     = 42
SEEDS    = [42, 123, 456, 789, 2024, 7, 13, 99, 200, 333, 1, 2, 3, 4, 5]
N_SPLITS = 10

# ANN convergence thresholds are set per dataset in data.py (meta["vl_limit"]):
# a seed counts as converged when its best validation loss is below the
# threshold. The loss differs by dataset (MAE for ann_standard, MSE for
# ann_small), so the thresholds are not on one scale.

# ── Additional leakage arms (Arm 3: derived-variable, Arm 4: feature-selection) ─
# Group column for the neighbourhood-level aggregate feature (Arm 3), per
# dataset — mirrors enc_cols' per-dataset grouping choice in data.py.
GROUP_COL = {
    "Melbourne":    "Suburb",
    "Ames":         "Neighborhood_enc",
    "King County":  "zipcode",
}
# Aggregated column for Arm 3. Property_Age (not Price) so the derived
# feature isn't a near-duplicate of the existing target-encoding arm.
AGG_COL = "Property_Age"
# k for SelectKBest in Arm 4.
K_FEATURES = 8
