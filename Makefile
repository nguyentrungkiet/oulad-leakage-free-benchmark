# Variables
WSTART ?= 2
WEND ?= 12
B ?= 5000

# Basic pipeline steps
csv2parquet:
	python benchmark_oulad.py csv2parquet

build_weeks:
	python benchmark_oulad.py build_weeks

build_features:
	python benchmark_oulad.py build_features

build_labels:
	python benchmark_oulad.py build_labels

make_splits:
	python benchmark_oulad.py make_splits

make_lomo_splits:
	python benchmark_oulad.py make_lomo_splits --seed 7 --k 4

# Model evaluation targets
eval_lr:
	python benchmark_oulad.py eval --start_week $(WSTART) --end_week $(WEND) --model lr

eval_xgb:
	python benchmark_oulad.py eval --start_week $(WSTART) --end_week $(WEND) --model xgb

eval_rf:
	python benchmark_oulad.py eval --start_week $(WSTART) --end_week $(WEND) --model rf

# LOMO Cross-Validation targets
lomo_splits:
	python benchmark_oulad.py make_lomo_splits

lomo_lr:
	python benchmark_oulad.py eval_lomo --start_week $(WSTART) --end_week $(WEND) --model lr

lomo_xgb:
	python benchmark_oulad.py eval_lomo --start_week $(WSTART) --end_week $(WEND) --model xgb

lomo_rf:
	python benchmark_oulad.py eval_lomo --start_week $(WSTART) --end_week $(WEND) --model rf

tables_across_mp:
	python benchmark_oulad.py tables_across_mp --start_week 8 --end_week 12

test_topk:
	python benchmark_oulad.py test_topk --start_week $(WSTART) --end_week $(WEND) --k_pcts 0.05 0.10 0.15

tables_topk:
	python benchmark_oulad.py tables_topk --start_week 8 --end_week 12 --k_pcts 0.05 0.10

plot_topk_curve:
	python benchmark_oulad.py plot_topk_curve --start_week 8 --end_week 12

bootstrap_ci:
	python benchmark_oulad.py bootstrap_ci --start_week 8 --end_week 12 --B $(B) --seed 42

# Analysis targets
plots_compare:
	python benchmark_oulad.py plot_metrics

tables_8_12:
	python benchmark_oulad.py tables_weeks_8_12

bootstrap_ci:
	python benchmark_oulad.py bootstrap_ci --start_week 8 --end_week 12 --B $(B)

# Utility targets
reliability:
	python benchmark_oulad.py reliability --week 8 --model lr

leaky_demo:
	python benchmark_oulad.py leaky_demo --week 4

leaky_vs_clean:
	python benchmark_oulad.py leaky_vs_clean --week 8 --model lr

leaky_vs_clean_all:
	python benchmark_oulad.py leaky_vs_clean --week 8 --model lr
	python benchmark_oulad.py leaky_vs_clean --week 8 --model xgb
	python benchmark_oulad.py leaky_vs_clean --week 8 --model rf

calibration_eval:
	python benchmark_oulad.py calibration_eval --start_week 2 --end_week 12 --model lr

calibration_eval_all:
	python benchmark_oulad.py calibration_eval --start_week 2 --end_week 12 --model lr
	python benchmark_oulad.py calibration_eval --start_week 2 --end_week 12 --model xgb
	python benchmark_oulad.py calibration_eval --start_week 2 --end_week 12 --model rf

decision_curve_ci:
	python benchmark_oulad.py decision_curve_ci --start_week 8 --end_week 12

# Manifest generation and analysis
dump_manifests:
	python scripts/dump_manifest_example.py

# Infrastructure targets
env:
	@echo "Creating conda environment from conda.yml..."
	# conda env create -f conda.yml
	# conda activate oulad-lomo

e2e:
	@echo "Running end-to-end test..."
	bash run_e2e.sh

checksums:
	@echo "Generating artifact checksums..."
	python scripts/make_checksums.py

zip_artifacts:
	@echo "Creating artifacts package..."
	@echo "Using PowerShell Compress-Archive (Windows) or zip (Unix/Linux)"
	powershell -Command "Compress-Archive -Path outputs/,splits.json,conda.yml,run_e2e.sh,README.md,LICENSE,CITATION.cff,tests/,scripts/ -DestinationPath artifacts_v1.0.0.zip -Force" || zip -r artifacts_v1.0.0.zip outputs/ splits.json conda.yml run_e2e.sh README.md LICENSE CITATION.cff tests/ scripts/

validate:
	@echo "Validating artifact structure..."
	python scripts/validate_artifacts.py

# Test targets
install_pytest:
	pip install pytest

test: install_pytest
	pytest tests/test_no_leakage.py -v

test_quick: install_pytest
	pytest tests/test_no_leakage.py::TestModelOutputIntegrity -v

test_leakage: install_pytest
	pytest tests/test_no_leakage.py::TestTemporalIntegrity tests/test_no_leakage.py::TestLeakageGuards -v

# Full pipeline target
all3: csv2parquet build_weeks build_features build_labels make_splits eval_lr eval_xgb eval_rf plots_compare tables_8_12

# Individual model pipelines
pipeline_lr: csv2parquet build_weeks build_features build_labels make_splits eval_lr
pipeline_xgb: csv2parquet build_weeks build_features build_labels make_splits eval_xgb  
pipeline_rf: csv2parquet build_weeks build_features build_labels make_splits eval_rf

# Complete analysis pipeline
full_analysis: all3 bootstrap_ci

# Clean targets
clean_outputs:
	rm -rf outputs/

clean_parquet:
	rm -rf parquet/

clean_all: clean_outputs clean_parquet
	rm -f splits.json work.duckdb

# Help target
help:
	@echo "OULAD LOMO Benchmark Pipeline"
	@echo "=============================="
	@echo ""
	@echo "Available targets:"
	@echo "  csv2parquet    - Convert CSV files to Parquet format"
	@echo "  build_weeks    - Build week index mapping"
	@echo "  build_features - Create weekly feature aggregations"
	@echo "  build_labels   - Generate binary labels from studentInfo"
	@echo "  make_splits    - Create train/val/test MP splits"
	@echo ""
	@echo "Model evaluation (use WSTART=2 WEND=12):"
	@echo "  eval_lr        - Evaluate Logistic Regression model"
	@echo "  eval_xgb       - Evaluate XGBoost model"
	@echo "  eval_rf        - Evaluate Random Forest model"
	@echo ""
	@echo "LOMO Cross-Validation:"
	@echo "  lomo_splits    - Create LOMO train/test splits"
	@echo "  lomo_lr        - LOMO evaluation for Logistic Regression"
	@echo "  lomo_xgb       - LOMO evaluation for XGBoost"
	@echo "  lomo_rf        - LOMO evaluation for Random Forest"
	@echo "  tables_across_mp - Generate cross-model comparison tables"
	@echo "  test_topk      - Test top-k precision/recall metrics"
	@echo "  tables_topk    - Create Top-k summary table from LOMO results"
	@echo "  plot_topk_curve - Plot Top-k precision curve from LOMO results"
	@echo "  bootstrap_ci   - Student-clustered bootstrap CIs from LOMO results"
	@echo "  decision_curve_ci - Decision curve analysis with 95% CIs"
	@echo "  dump_manifests - Generate manifest tables and LaTeX output"
	@echo ""
	@echo "Analysis:"
	@echo "  plots_compare  - Generate individual and comparison plots"
	@echo "  tables_8_12    - Create weeks 8-12 comparison table"
	@echo ""
	@echo "Pipeline targets:"
	@echo "  all3           - Run complete 3-model pipeline"
	@echo "  full_analysis  - Complete pipeline + bootstrap CI"
	@echo "  pipeline_lr    - Data prep + LR evaluation only"
	@echo "  pipeline_xgb   - Data prep + XGB evaluation only"  
	@echo "  pipeline_rf    - Data prep + RF evaluation only"
	@echo ""
	@echo "Infrastructure:"
	@echo "  env            - Create conda environment"
	@echo "  e2e            - Run end-to-end test"
	@echo "  checksums      - Generate artifact checksums"
	@echo "  zip_artifacts  - Create publication-ready artifact package"
	@echo "  validate       - Validate artifact structure"
	@echo "  test           - Run anti-leakage tests"
	@echo ""
	@echo "Utilities:"
	@echo "  reliability    - Generate reliability diagram"
	@echo "  leaky_demo     - Demonstrate temporal leakage effects"
	@echo "  clean_all      - Remove all generated files"
	@echo ""
	@echo "Variables:"
	@echo "  WSTART=2       - Start week for evaluation"
	@echo "  WEND=12        - End week for evaluation"
	@echo "  B=5000         - Bootstrap samples for CI"

.PHONY: csv2parquet build_weeks build_features build_labels make_splits eval_lr eval_xgb eval_rf lomo_splits lomo_lr lomo_xgb lomo_rf tables_across_mp test_topk tables_topk plot_topk_curve plots_compare tables_8_12 bootstrap_ci decision_curve_ci dump_manifests reliability leaky_demo all3 pipeline_lr pipeline_xgb pipeline_rf full_analysis env e2e checksums zip_artifacts validate test clean_outputs clean_parquet clean_all help
