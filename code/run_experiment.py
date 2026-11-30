#!/usr/bin/env python3
"""Run the model-training stages of the study.

Stage ``main`` (``run_main_experiment.run_all_datasets``) trains every model on
all three datasets and writes code/outputs/checkpoint_results.csv and the
per-seed and feature-importance outputs. Stage ``diagnostics``
(``run_diagnostics.run_all_diagnostics``) reads that checkpoint and runs the
temporal, tree-boundary, ANN-sensitivity and missing-data analyses. Both need
the raw data in data/ and TensorFlow.

Usage (from the repository root):
    python -m code.run_experiment                      # both stages
    python -m code.run_experiment --stage main
    python -m code.run_experiment --stage diagnostics
"""

import argparse
import os
import sys

# Ensure the repository root is on the path so code.* imports resolve
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# Ensure outputs directory exists
os.makedirs(os.path.join(PROJECT_DIR, "code", "outputs", "figures"), exist_ok=True)


def main():
    """Parse ``--stage`` and run the selected stage(s)."""
    parser = argparse.ArgumentParser(
        description="Train the models for the leakage study"
    )
    parser.add_argument(
        "--stage", choices=["main", "diagnostics"], default=None,
        help="Run one stage. Default: run both, main first."
    )
    args = parser.parse_args()

    if args.stage is None or args.stage == "main":
        from code.run_main_experiment import run_all_datasets
        print("=" * 60)
        print("  MAIN EXPERIMENT: all datasets")
        print("=" * 60)
        run_all_datasets()
        print("\nMain experiment complete. Checkpoint saved.")

    if args.stage is None or args.stage == "diagnostics":
        from code.run_diagnostics import run_all_diagnostics
        print("=" * 60)
        print("  DIAGNOSTICS: temporal analysis, sensitivity analyses, figures")
        print("=" * 60)
        run_all_diagnostics()
        print("\nDiagnostics complete.")


if __name__ == "__main__":
    main()
