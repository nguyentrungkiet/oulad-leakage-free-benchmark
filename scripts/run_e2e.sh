#!/usr/bin/env bash
set -euo pipefail

# 0) Env
conda env update -f conda.yml || conda env create -f conda.yml
conda activate oulad-benchmark

# 1) (Ví dụ) build feature cho tuần 2..12, theo cấu trúc project hiện có
# Điều chỉnh lệnh cho khớp module của bạn:
python -m src.build_features --start_week 2 --end_week 12

# 2) Train + LOMO evaluate + calibrate (isotonic per-model, per-week, on validation MPs)
python benchmark_oulad.py lomo \
  --models LR XGB RF \
  --start_week 2 --end_week 12 \
  --preds_dir outputs/lomo

# 3) Clustered bootstrap theo student (weeks 8..12) + bảng/latex
python benchmark_oulad.py bootstrap_ci \
  --start_week 8 --end_week 12 \
  --B 5000 --seed 42 --n_bins 10 \
  --preds_dir outputs/lomo

# 4) Vẽ CI figures (AUC, PR-AUC, reliability, top-k)
python plots.py ci_by_week --preds_dir outputs/lomo --out_dir outputs/figs
python plots.py reliability --week 8  --preds_dir outputs/lomo --out outputs/figs/reliability_week_8_compare_ci.png
python plots.py reliability --week 10 --preds_dir outputs/lomo --out outputs/figs/reliability_week_10_compare_ci.png
python plots.py topk_ci --weeks 8 12 --preds_dir outputs/lomo --out outputs/figs/topk_curve_ci.png

echo "Done. See outputs/ and outputs/tables/."
