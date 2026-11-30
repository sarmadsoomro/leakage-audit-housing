# Reproduction targets. Run from the repository root:  make <target>
# One target per table/figure of the paper (see README.md for the full map),
# grouped by the script that produces it. Targets marked [data] need the raw
# CSV files in data/ (see data/README.md); [train] targets retrain models and
# overwrite files in code/outputs/; [fast] targets only read stored outputs.
#
#   make help            list the targets
#   make test            run the test suite
#   make reproduce-all   run every step in dependency order (about 19 h on an Apple M4)
#
# reproduce-all stops at the first failing step and writes no log files.
# test and check-folds print SKIPPED when the outputs they read are missing.

PY ?= python3
RUN = $(PY) -m code

.PHONY: help test check-data check-folds reproduce-all \
        train-main tost diagnostics arms-3-4 \
        table-5 table-6 table-7 table-8 table-9 table-10 \
        figure-2 figure-3 \
        table-S2 table-S3 table-S4 table-S5 table-S6 table-S7 table-S8 table-S10 table-S11 \
        table-S14 table-S15 table-S16 table-S17 table-S18 table-S19 table-S20 \
        figure-S4 figure-S5 figure-S6 figure-S7 figure-S8 figure-S9 figure-S12 \
        figure-S13 figure-S14 figure-S15 \
        uncorrected-ttest dollar-shift te-only-vs-bundle ann-scaling-only

help:
	@grep -E '^[a-zA-Z0-9_ -]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

# Stored outputs that the tests and the fold check read.
FOLD_NEEDS = code/outputs/checkpoint_results.csv
TEST_NEEDS = $(FOLD_NEEDS) code/outputs/tost_sweep.csv \
             code/outputs/corrected_inference.csv code/outputs/secondary_corrected_inference.csv
# $(call run_if_present,files,command): run command only if every file exists.
run_if_present = missing=""; for f in $(1); do [ -f "$$f" ] || missing="$$missing $$f"; done; \
	if [ -n "$$missing" ]; then \
	  echo "SKIPPED $@: nothing was run. Missing:$$missing. See 'Reproduce from scratch' in README.md."; \
	else $(2); fi

test: ## run the test suite (tests needing data/ are skipped without it)
	@$(call run_if_present,$(TEST_NEEDS),$(PY) -m pytest code/tests)

check-data: ## [data] verify the three raw files against data/SHA256SUMS
	$(PY) -c "from code.data import verify_raw; [print('OK', verify_raw(f)) for f in ('Melbourne_housing_FULL.csv', 'AmesHousing.csv', 'kc_house_data.csv')]"

check-folds: ## [fast] regenerate the fold assignments and compare with folds/ (after train-main and tost)
	@$(call run_if_present,$(FOLD_NEEDS),$(RUN).folds_regenerate --check)

# ── Training stages ──────────────────────────────────────────────────────────
train-main: ## [data][train] main experiment: checkpoint_results.csv, ANN seeds, figures 06-08
	$(RUN).run_experiment --stage main

tost: ## [data][train] paired-CV fold arrays of both arms and tost_sweep.csv (after train-main)
	$(RUN).tost_from_paired_folds

arms-3-4: ## [data][train] Arms 3 and 4 only (already part of train-main)
	$(RUN).run_arms_3_4

diagnostics: ## [data][train] temporal, tree-boundary, ANN sensitivity, missing data; figures 01-05, 14-16
	$(RUN).run_experiment --stage diagnostics

# ── Main paper ───────────────────────────────────────────────────────────────
table-5: train-main ## test-set R^2 (checkpoint_results.csv, ann_seed_stability.csv)

table-6: ## [fast] corrected t, p, 90% CI and TOST (corrected_inference.csv)
	$(RUN).corrected_inference

table-7: ## [data][train] protocol robustness (robustness_protocols.csv)
	$(RUN).robustness

table-8: diagnostics ## tree-boundary diagnostic (tree_boundary_diagnostic.csv)

table-9 table-10: ## [fast] Arms 3/4 corrected p (secondary_corrected_inference.csv)
	$(RUN).secondary_corrected_inference

figure-2: ## split/CV schematic (needs pdflatex; writes figure_sources/split_cv_schematic.pdf)
	cd figure_sources && pdflatex -interaction=nonstopmode split_cv_schematic.tex

figure-3: ## [fast] equivalence forest plot (images/fig03_forest_corrected.png)
	$(RUN).generate_forest_plot --no-sig-markers images/fig03_forest_corrected.png

# ── Supplementary ────────────────────────────────────────────────────────────
table-S2: diagnostics ## missing-value rates (missingness.csv)
table-S3 table-S4 table-S5: train-main ## baselines, CV R^2, ANN convergence
table-S6: ## [data] price-trend slopes (price_slopes.csv)
	$(RUN).price_slopes
table-S7 table-S10 table-S11: diagnostics ## causal temporal test, ANN sensitivity, temporal effects
table-S8: train-main diagnostics ## leakage magnitude comparison (checkpoint, temporal_stats.csv)

table-S14 table-S15: ## [data] row filtering and feature lists (filtering_*.csv, feature_lists.csv)
	$(RUN).filtering_and_feature_tables

table-S16: ## [data][train] out-of-fold target-encoding sensitivity (oof_te_sensitivity_*.csv)
	$(RUN).oof_target_encoding_sensitivity

table-S17: ## [data][train] step-wise ablation (stepwise_ablation_*.csv)
	$(RUN).stepwise_ablation

table-S18: ## [data][train] samples-per-category sweep (category_sparsity_*.csv)
	$(RUN).category_sparsity_sweep

table-S19: ## [data] bound translation (margin_translation.csv; needs table-S17 outputs)
	$(RUN).margin_translation

table-S20: ## [data][train] Holm adjustment and rescaling control
	$(RUN).holm_adjust
	$(RUN).rescale_control

figure-S4 figure-S15: diagnostics ## actual vs predicted (05), temporal effects (04) in code/outputs/figures/
figure-S7 figure-S9 figure-S12: train-main ## feature importance (06), market regimes (08), ANN seeds (07) in images/

figure-S5: ## [data] calibration (code/outputs/figures/12_calibration.png)
	$(RUN).calibration_figure

figure-S6: ## [fast] CV performance with corrected GB-vs-ANN p (images/02_cv_performance_corrected.png)
	$(RUN).render_effect_and_cv_figures

figure-S8: diagnostics ## coefficient-of-variation confound (images/15_cv_confound.png)

figure-S13: ## [fast] leakage vs samples per category (code/outputs/figures/03_spc_leakage.png)
	$(RUN).render_figures_from_checkpoint

figure-S14: ## [fast] Ames ANN threshold sweep (images/14_ann_threshold_sweep.png)
	$(RUN).render_ann_threshold_sweep

# ── Outputs quoted in the text ───────────────────────────────────────────────
dollar-shift: ## [data] per-property dollar translation (dollar_shift.csv)
	$(RUN).dollar_shift

ann-scaling-only: ## [data][train] ANN scaling-only leakage (ann_scaling_only_*.csv)
	$(RUN).ann_scaling_only

te-only-vs-bundle: ## [fast] largest TE-only vs Bundle fold gap (te_only_vs_bundle.csv)
	$(RUN).te_only_vs_bundle

uncorrected-ttest: ## [fast] uncorrected paired t-test, for comparison (uncorrected_paired_ttest.csv)
	$(RUN).uncorrected_paired_ttest

# ── Everything, in dependency order ──────────────────────────────────────────
reproduce-all: check-data ## [data][train] all steps in order; overwrites code/outputs/
	$(RUN).run_experiment --stage main
	$(RUN).tost_from_paired_folds
	$(RUN).run_experiment --stage diagnostics
	$(RUN).robustness
	$(RUN).price_slopes
	$(RUN).dollar_shift
	$(RUN).calibration_figure
	$(RUN).filtering_and_feature_tables
	$(RUN).corrected_inference
	$(RUN).secondary_corrected_inference
	$(RUN).oof_target_encoding_sensitivity
	$(RUN).holm_adjust
	$(RUN).stepwise_ablation
	$(RUN).te_only_vs_bundle
	$(RUN).margin_translation
	$(RUN).rescale_control
	$(RUN).category_sparsity_sweep
	$(RUN).ann_scaling_only
	$(RUN).generate_forest_plot --no-sig-markers images/fig03_forest_corrected.png
	$(RUN).render_effect_and_cv_figures
	$(RUN).render_figures_from_checkpoint
	$(RUN).render_ann_threshold_sweep
	$(RUN).uncorrected_paired_ttest
