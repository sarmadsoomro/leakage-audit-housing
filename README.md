# Preprocessing-leakage magnitude in housing-price regression: analysis code

Code, stored outputs and fold assignments for the paper *A Reusable Leakage-Audit
Protocol for Tabular Regression: Measuring Preprocessing-Leakage Magnitude Across
Three Housing Markets* (Hakim and Soomro).

The study measures how much fitting target encoding, KNN imputation and min-max
scaling on the full dataset before splitting (the leaky pipeline) changes test
R² compared with fitting them on training rows only, on three housing datasets
(Melbourne, Ames, King County) with Gradient Boosting, Random Forest and a neural
network. Each contrast is tested for significance with the corrected resampled
t-test and for practical equivalence with two one-sided tests (TOST) against an
explicit R² bound.

The general-purpose tool built from this protocol is the separate `tabaudit`
package. This repository reproduces the paper's numbers.

## Contents

| Path | What it holds |
|------|---------------|
| `code/` | Analysis package (run as `python -m code.<module>`); every module's docstring says what it reads and writes |
| `code/outputs/` | Stored outputs used in the paper (CSV, JSON, NPZ) |
| `code/tests/` | Test suite (`pytest`) |
| `folds/` | The 10-fold CV assignment of every row, per dataset |
| `figure_sources/` | LaTeX/TikZ source of the split and cross-validation schematic |
| `data/` | Checksums and download notes; no data file is included |
| `Makefile` | One target per table and figure, plus `reproduce-all` |
| `requirements-lock.txt` | Exact package versions used |

The package is named `code`, as in the paper's file paths. It shadows Python's
standard-library `code` module, so run everything from the repository root with
`python -m code.<module>` (or `make`), which puts the root first on the path.

## Installation

Use **Python 3.11.9 exactly** (tested on macOS, Apple silicon). A plain
`python3.11` can resolve to another patch release, so install 3.11.9 with
[pyenv](https://github.com/pyenv/pyenv):

```bash
brew install pyenv                 # macOS; other systems: see the pyenv page
pyenv install 3.11.9
"$(pyenv root)/versions/3.11.9/bin/python" -m venv .venv
.venv/bin/python --version         # must print: Python 3.11.9
.venv/bin/pip install -r requirements-lock.txt
make PY=.venv/bin/python test      # runs against the stored outputs
```

`make figure-2` also needs `pdflatex` with TikZ (PGF), `xcolor` and
`geometry`; it was tested with TeX Live 2026 (basic scheme, pdfTeX 1.40.29).
No other target needs LaTeX.

`requirements-lock.txt` pins all 54 packages, including TensorFlow 2.19.1 and
Keras 3.15.1 for the neural network. The scripts that only read stored outputs
need NumPy, pandas, SciPy and matplotlib; they do not import TensorFlow.

## Data

No data file is included. The three datasets are public; download them from the
pages below, place them in `data/` under these exact names, and check them:

| File | Source | SHA-256 |
|------|--------|---------|
| `Melbourne_housing_FULL.csv` | https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market | `b0431746ca49a2131ade9a9ce4a7bb2b38bd670bf11981dd62f8e19c0ed660ac` |
| `AmesHousing.csv` | https://www.kaggle.com/datasets/prevek18/ames-housing-dataset (original data: De Cock, 2011) | `65a1cbb89c2b58b11674097135dd04e710df5db726bcfe6ec551de38b44e4911` |
| `kc_house_data.csv` | https://www.kaggle.com/datasets/harlfoxem/housesalesprediction | `d0875baa0251b21d4bdc9d2ae940a4fe0bb6009824f23dd0e2a5b2bf04557b7e` |

```bash
make check-data                    # or: shasum -a 256 -c data/SHA256SUMS
```

Kaggle needs a free account to download. Each loader in `code/data.py` checks
the file's SHA-256 before reading it and stops with the download page and the
expected location if the file is missing or different. Check each source's
terms of use before redistributing the data; this repository makes no licence
statement about them. More detail: `data/README.md`.

## Reproducing the paper

Targets marked *fast* read only the stored outputs in `code/outputs/` and need
neither the data nor TensorFlow. Targets marked *data* need the raw files;
*train* targets retrain models and overwrite files in `code/outputs/`.

```bash
make help                                   # list all targets
make PY=.venv/bin/python table-6            # fast: corrected inference for the main leakage table
make PY=.venv/bin/python reproduce-all      # data + train: every step, in dependency order (about 19 h)
```

Pass `PY=.venv/bin/python` to every `make` command unless the virtual
environment is activated.

Some targets retrain even though their table looks like a lookup: `table-5`,
`table-8`, `table-S2` to `table-S5`, `table-S7`, `table-S8`, `table-S10`,
`table-S11` and `figure-S4`, `-S7`, `-S8`, `-S9`, `-S12`, `-S15` run
`train-main`, `diagnostics`, or both.

### Reproduce from scratch

This regenerates the stored outputs starting from the three raw files. It was
run on a copy with `code/outputs/` deleted. If you delete the stored outputs,
keep `oof_te_sensitivity_env.txt` and `oof_te_sensitivity_alt_env/`, which no
target regenerates.

`make reproduce-all` runs steps 1-24 below. It is one make recipe: it stops at
the first failing step and writes no log files, so redirect its output if you
need a log. To resume after a failure, run the remaining targets one at a time
in this order. It does not run `figure-2`, `arms-3-4` (Arms 3 and 4 are already
part of `train-main`), `test` or `check-folds`.

| Step | Target (module) | Needs, besides `data/` for *data* steps | Time (s) |
|------|-----------------|------------------------------------------|----------|
| 1 | `check-data` | raw files | 3 |
| 2 | `train-main` | raw files | 4768 |
| 3 | `tost` | step 2 (`checkpoint_results.csv`) | 616 |
| 4 | `diagnostics` | step 2 (`checkpoint_results.csv`, `ann_seed_stability.csv`, `checkpoint_predictions.npz`) | 8317 |
| 5 | `table-7` | raw files | 3868 |
| 6 | `table-S6` | raw files | 5 |
| 7 | `dollar-shift` | steps 2-3 | 3 |
| 8 | `figure-S5` | steps 2-3 | 38 |
| 9 | `table-S14` | raw files | 4 |
| 10 | `table-6` (fast) | steps 2-3 (`checkpoint_results.csv`, `tost_sweep.csv`) | 1 |
| 11 | `table-9` (fast) | steps 2-3 | 1 |
| 12 | `table-S16` | steps 2-3 | 1452 |
| 13 | `holm_adjust` (first half of `table-S20`) | steps 10 and 12 | under 1 |
| 14 | `table-S17` | steps 2-3 | 2638 |
| 15 | `te-only-vs-bundle` (fast) | step 14 | under 1 |
| 16 | `table-S19` | step 14 | 1 |
| 17 | `rescale_control` (second half of `table-S20`) | raw files | 1558 |
| 18 | `table-S18` | steps 2-3 | 42573 |
| 19 | `ann-scaling-only` | step 2 (`ann_seed_stability.csv`) | 1710 |
| 20 | `figure-3` (fast) | steps 2, 3, 10 | 3 |
| 21 | `figure-S6` (fast) | steps 2, 3, 11 | 2 |
| 22 | `figure-S13` (fast) | steps 2-4 (`temporal_stats.csv`) | 2 |
| 23 | `figure-S14` (fast) | step 4 (`ann_ames_threshold_sweep.csv`) | 1 |
| 24 | `uncorrected-ttest` (fast) | steps 2-3 | under 1 |
| 25 | `check-folds` | steps 2-3 | 3 |
| 26 | `test` | steps 2, 3, 10 and 11 | 10 |
| 27 | `figure-2` | LaTeX only | under 1 |

Steps 13 and 17 are run together by `make table-S20`, which therefore needs
steps 10 and 12 first. `make test` and `make check-folds` read stored outputs:
when those are missing they print a message starting `SKIPPED` and exit
without running anything, so run them after the steps shown. A skipped run is
not a passed run. Running `pytest` directly without the outputs fails at
collection.

Main-text tables 1-4 and 11 (literature synthesis, dataset description, design
summary, model configuration, evidence status) and Figure 1 (pipeline diagram,
TikZ in the manuscript) contain no computed results and have no script.

### Paper item → command → script → output

All outputs are in `code/outputs/` unless a path is given. "Train" in the
command column means the item comes from a training stage: `make train-main`
(`run_main_experiment.py`) or `make diagnostics` (`run_diagnostics.py`).

**Main paper**

| Item | Content | Command | Script | Output |
|------|---------|---------|--------|--------|
| Fig. 2 | Split and CV schematic | `make figure-2` | `figure_sources/split_cv_schematic.tex` (pdflatex) | `figure_sources/split_cv_schematic.pdf`; in the paper: `fig_s1_split_cv_schematic.png`, a PNG rendering of this PDF |
| Table 5 | Leakage-free test R² | `make train-main` | `run_main_experiment.py` | `checkpoint_results.csv` (`GB_R2`, `RF_R2`, `ANN_R2`); ANN all-seed mean and sample SDs from `ann_seed_stability.csv` |
| Table 6 | Leakage effect: ΔR², 90% CI, corrected t and p, TOST | `make table-6` (fast) | `corrected_inference.py` | `corrected_inference.csv`; ANN rows: `checkpoint_results.csv` (`Delta_ANN`) |
| Fig. 3 | Equivalence forest plot | `make figure-3` (fast) | `generate_forest_plot.py --no-sig-markers` | `images/fig03_forest_corrected.png` |
| Table 7 | Protocol robustness | `make table-7` | `robustness.py` | `robustness_protocols.csv` |
| Table 8 | Tree-boundary diagnostic | `make diagnostics` | `run_diagnostics.py` | `tree_boundary_diagnostic.csv` |
| Tables 9, 10 | Arm 3 (derived variable), Arm 4 (feature selection) | `make train-main`, then `make table-9` (fast) | `run_main_experiment.py` (`leakage_arms.py`); `secondary_corrected_inference.py` | `checkpoint_results.csv` (`Arm3_*`, `Arm4_*`); `secondary_corrected_inference.csv` |
| Text | Bound sensitivity (±0.005, ±0.015) | `make tost` | `tost_from_paired_folds.py` | `tost_sweep.csv` |
| Text | ANN scaling-only effect | `make ann-scaling-only` | `ann_scaling_only.py` | `ann_scaling_only_summary.csv` |

**Supplementary material**

| Item | Content | Command | Script | Output |
|------|---------|---------|--------|--------|
| Table S2 | Missing-value rates | `make diagnostics` | `run_diagnostics.py` | `missingness.csv` |
| Table S3 | Baseline models | `make train-main` | `run_main_experiment.py` | `checkpoint_results.csv` (`LR_R2`, `Ridge_R2`, `DT_R2`) |
| Table S4 | 10-fold CV R² | `make train-main` | `run_main_experiment.py` | `checkpoint_results.csv` (`CV_GB`, `CV_RF`, `CV_ANN`) |
| Table S5 | ANN convergence | `make train-main` | `run_main_experiment.py` | `ann_seed_stability.csv` |
| Table S6 | Price-trend slopes | `make table-S6` | `price_slopes.py` | `price_slopes.csv` |
| Table S7 | Causal temporal test | `make diagnostics` | `run_diagnostics.py` | `causal_temporal_test.csv` |
| Table S8 | Leakage magnitude comparison | `make train-main`, `make diagnostics` | both | `checkpoint_results.csv`, `temporal_stats.csv` |
| Table S10 | ANN target-encoding sensitivity | `make diagnostics` | `run_diagnostics.py` | `ann_preprocessing_sensitivity.csv` |
| Table S11 | Temporal split effects | `make diagnostics` | `run_diagnostics.py` | `temporal_stats.csv`, `checkpoint_results.csv` (`Temp_*`) |
| Table S13 | `tabaudit` 0.2.0 on Bike-Sharing | in the `tabaudit` package (needs network access on first run) | `examples/bike_sharing.py` there | printed by the example; it prints `0.0000` where the table says `<0.0001` |
| Table S14 | Row filtering per dataset | `make table-S14` | `filtering_and_feature_tables.py` | `filtering_melbourne.csv`, `filtering_ames.csv`, `filtering_king_county.csv` |
| Table S15 | Final feature lists | `make table-S15` | `filtering_and_feature_tables.py` | `feature_lists.csv` |
| Table S16 | Out-of-fold target-encoding sensitivity | `make table-S16` | `oof_target_encoding_sensitivity.py` | `oof_te_sensitivity_summary.csv` (folds: `oof_te_sensitivity_folds.csv`) |
| Table S17 | Step-wise ablation | `make table-S17` | `stepwise_ablation.py` | `stepwise_ablation_summary.csv` (folds: `stepwise_ablation_folds.csv`) |
| Table S18 | Samples-per-category sweep | `make table-S18` | `category_sparsity_sweep.py` | `category_sparsity_summary.csv`, `category_sparsity_levels.csv` |
| Table S19 | Bound translated into prediction error | `make table-S19` | `margin_translation.py` | `margin_translation.csv` |
| Table S20 | Holm adjustment; rescaling control | `make table-S20` | `holm_adjust.py`; `rescale_control.py` | `holm_adjusted_pvalues.csv`; `rescale_control.csv` |
| Fig. S4 | Actual vs predicted | `make diagnostics` | `run_diagnostics.py` (`figures.py`) | `figures/05_actual_vs_pred.png` |
| Fig. S5 | Calibration by price quartile | `make figure-S5` | `calibration_figure.py` | `figures/12_calibration.png` |
| Fig. S6 | 10-fold CV performance | `make figure-S6` (fast) | `render_effect_and_cv_figures.py` | `images/02_cv_performance_corrected.png` |
| Fig. S7 | Feature importance | `make train-main` | `run_main_experiment.py` | `images/06_feature_importance.png` |
| Fig. S8 | Coefficient-of-variation confound | `make diagnostics` | `run_diagnostics.py` | `images/15_cv_confound.png`, `cv_confound.csv` |
| Fig. S9 | Market regimes and split dates | `make train-main` | `run_main_experiment.py` | `images/08_market_regime_splits.png` |
| Fig. S12 | ANN seed stability | `make train-main` | `run_main_experiment.py` | `images/07_ann_seed_stability.png` |
| Fig. S13 | Leakage vs samples per category | `make figure-S13` (fast) | `render_figures_from_checkpoint.py` | `figures/03_spc_leakage.png` |
| Fig. S14 | Ames ANN threshold sweep | `make figure-S14` (fast) | `render_ann_threshold_sweep.py` | `images/14_ann_threshold_sweep.png` |
| Fig. S15 | Temporal split effects | `make diagnostics` | `run_diagnostics.py` (`figures.py`) | `figures/04_temporal.png` |
| Text | Dollar translation of the GB effect | `make dollar-shift` | `dollar_shift.py` | `dollar_shift.csv` |

Apart from Fig. 2, the figure outputs listed above have the same file names as
in the paper. The scripts also write figures that the paper does not include:
`images/01_preprocessing_effects.png`, `images/16_tree_boundary_diagnostic.png`,
`code/outputs/figures/01_preprocessing.png` and
`code/outputs/figures/02_cv_performance.png`.

`make diagnostics` also writes `images/14_ann_threshold_sweep.png` with older
legend labels; `make figure-S14` redraws it with the labels used in the paper.

Not covered by scripts: Table S1 (research-question mapping), Table S9
(domain framework), Table S12 (published benchmarks) and Figure S11
(flowchart) contain no computed results; Figures S1-S3 and S10 (correlations,
price distributions, Melbourne missingness, expanding-window fold timeline)
are descriptive plots made outside this pipeline and are not included.

Further outputs not shown in the paper: `uncorrected_paired_ttest.csv` (the
uncorrected paired t-test, for comparison), `te_only_vs_bundle.csv`,
`category_sparsity_folds.csv`, `ann_scaling_only_seeds.csv`,
`feature_importance_summary.csv`. The held-out predictions of the
samples-per-category sweep (`category_sparsity_preds.npz`, 56 MB) are not
included; `category_sparsity_sweep.py` writes them.

### Four stored files that no target produces

They are kept for transparency; the paper's numbers come from the files the
targets write.

- `oof_te_sensitivity_alt_env/` (three files): the same script,
  `oof_target_encoding_sensitivity.py`, run in a second software environment
  (Python 3.11.9, NumPy 2.2.6, pandas 2.3.0, SciPy 1.16.0, scikit-learn 1.7.0,
  recorded in its `oof_te_sensitivity_meta.json`). It gave the same verdicts.
- `oof_te_sensitivity_env.txt`: the main package versions of the environment
  used for the stored run of the same script outside that folder; they match
  `requirements-lock.txt`.

### Fold assignments

Every CV analysis uses `KFold(n_splits=10, shuffle=True, random_state=42)` over
the row positions of the cleaned data frame. The assignments are stored in
`folds/fold_assignments_<dataset>.csv` and depend only on the row count
(Melbourne 26,711; Ames 2,868; King County 21,179). `make check-folds`
regenerates and compares them; with the data present it also checks the loader
row counts. The per-fold R² of both arms is stored at full precision in
`checkpoint_results.csv` (`cv_gb_folds`, `cv_rf_folds`, `cv_ann_folds`,
`cv_gb_lk_folds`, `cv_rf_lk_folds`, `Arm3_cv_folds`, `Arm4_cv_folds`), so all
inference can be recomputed without retraining.

### What reproduces exactly

Gradient Boosting and Random Forest use seed 42 and are deterministic on one
machine. Across platforms and BLAS libraries the 300-tree GB fits differ in
the last digits; recomputed per-fold R² differed from the stored values by up
to 4.3e-3 on Ames folds in a cross-platform check, and the training scripts
stop if the difference exceeds 6e-3 (`FOLD_ATOL` in
`tost_from_paired_folds.py`). Neural-network training (TensorFlow/Keras) is not
bit-reproducible in general, so ANN numbers can drift on a re-run.
With the stored
outputs as inputs, the fast targets that write CSV files (`table-6`,
`table-9`, `te-only-vs-bundle`, `uncorrected-ttest`) reproduced the stored
files exactly on the machine below.

In a full from-scratch run on the machine below, every regenerated data file
matched the stored one to within 1e-10, except four price-unit columns
(`rmse_price` and `mae_price` in `stepwise_ablation_folds.csv` and
`category_sparsity_folds.csv`; largest difference 2.1e-10 on values of about
1e5, a relative difference near 5e-15). The neural-network outputs were
identical in that same-machine run.

## Nadeau-Bengio variance ratio: four conventions

The corrected resampled t-test (Nadeau and Bengio, 2003) multiplies the variance
of the mean fold difference by (1/k + n_test/n_train). With 10-fold CV the
folds differ in size by one row, and the scripts take n_test/n_train in four
ways:

| Convention | Used by |
|------------|---------|
| exactly 1/9 | `corrected_inference.py`, `secondary_corrected_inference.py`, `stepwise_ablation.py`, `category_sparsity_sweep.py` (1/(k-1)) |
| sizes of the first fold | `oof_target_encoding_sensitivity.py` |
| sizes of the last fold | `tost_from_paired_folds.py` (`tost_sweep.csv`) |
| mean fold sizes (integer part) | `robustness.py` |

Relative to exactly 1/9, the other conventions change the standard error by at
most 0.02% for Melbourne and King County and at most 0.08% for Ames (the
smallest dataset, where one row is a larger share of a fold). No verdict depends
on the choice. In the `train_trim` protocol of `robustness.py` the training
folds are smaller because trimming removes rows, and the mean-size ratio
reflects those actual sizes.

## Runtime and memory

Measured on an Apple M4 (10 cores, 16 GB RAM), macOS, Python 3.11.9, in one
run of each step, one step at a time. The seconds per step are in the table
under *Reproduce from scratch*; steps 1-24 took 67,564 s (about 18.8 h).
`table-S18` (step 18) took 42,573 s (11 h 50 min) and processes the datasets
one after another. `arms-3-4`, which is not part of `reproduce-all`, took
2,609 s. Other fast targets take a few seconds or less.

**Memory.** Use a machine with at least 16 GB of RAM; no smaller machine was
tried. Peak memory was not recorded. Two snapshots taken during the run: the
`table-S18` process held about 5.3 GB resident, and during `table-7`, which
starts 8 worker processes, system swap use was 10.6 of 11.3 GB (with other
programs open). Swapping may have lengthened the times measured around that
step.

## Tests

```bash
make test                    # or: python -m pytest code/tests
```

Some tests read the stored outputs (see *Reproduce from scratch*); tests that
need the raw Melbourne file are skipped when it is absent.

## How to cite

The paper (manuscript under review):

> Hakim, M., & Soomro, S. A Reusable Leakage-Audit Protocol for Tabular
> Regression: Measuring Preprocessing-Leakage Magnitude Across Three Housing
> Markets. Manuscript under review.

The `tabaudit` package: DOI 10.5281/zenodo.24667022.

This archive: see `.zenodo.json`.

## References for the statistical methods

- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239-281.
- Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)*, 3-12.
- Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, 15, 657-680.
- Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*, 8, 355-362.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6, 65-70.
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *SIGKDD Explorations*, 3(1), 27-32.
- De Cock, D. (2011). Ames, Iowa: Alternative to the Boston housing data as an end of semester regression project. *Journal of Statistics Education*, 19(3).

## Licence

Code: MIT (see `LICENSE`). The datasets are not part of this repository; the
stored outputs are statistics and predictions computed from them.
