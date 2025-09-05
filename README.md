# OULAD Leakage-Free Benchmark (LOMO, week-by-week)

**Code under MIT; artifacts on Zenodo carry 'For academic verification only' notice.**

A temporal leakage-free benchmark for student dropout prediction using the Open University Learning Analytics Dataset (OULAD), implementing Leave-One-Module-Out (LOMO) cross-validation with strict week-by-week evaluation.

## Features

- **Temporal Integrity**: No future information leakage in features or evaluation
- **LOMO Cross-Validation**: Leave-One-Module-Out for robust generalization assessment
- **Week-by-Week Evaluation**: Realistic early warning system simulation
- **Statistical Robustness**: Student-clustered bootstrap confidence intervals
- **Calibration**: Isotonic calibration per model, per week, on validation MPs

## Reproducibility Quick Start

```bash
# 1. Setup environment
conda env create -f conda.yml
conda activate oulad-benchmark

# 2. Run end-to-end pipeline
chmod +x scripts/run_e2e.sh
./scripts/run_e2e.sh

# 3. Generate checksums for verification
chmod +x scripts/make_checksums.sh
./scripts/make_checksums.sh
```

## Anti-leakage Guarantees

Our benchmark implements strict temporal constraints to prevent data leakage:

1. **Features ≤ week t**: Only data up to week t used for prediction at week t
2. **Assessment masking**: Assessments with due dates > t are masked out
3. **Scaler fitting**: Feature scalers fitted only on training Module Presentations (MPs)
4. **Calibration scope**: Isotonic calibration fitted only on validation MPs per week

These guarantees ensure realistic early warning system evaluation without future information bias.

## Artifacts (Zenodo – Restricted)

Artifacts (CSV/figures/manifests) are hosted on Zenodo (Restricted, For academic verification only). 
DOI: `10.5281/zenodo.17054816`. Use the checksums to verify integrity.

The artifacts include:
- LOMO cross-validation predictions (CSV)
- Performance metrics with confidence intervals
- Publication-ready figures (PNG)
- LaTeX tables for manuscript
- Comprehensive manifests

## Security/Copy-prevention Note

Only generated artifacts are available on Zenodo (Restricted). Raw OULAD data are NOT redistributed. 
Researchers must obtain OULAD directly from the Open University Learning Analytics Dataset.

## How to Verify

To verify artifact integrity:

1. Download artifacts from Zenodo (restricted access)
2. Run checksums generation:
   ```bash
   ./scripts/make_checksums.sh
   ```
3. Compare generated `manifests/CHECKSUMS.sha256` with the one provided on Zenodo
4. Verify the manifest checksum itself:
   ```bash
   sha256sum -c manifests/CHECKSUMS.sha256.sha256
   ```

## Models Evaluated

- **Logistic Regression (LR)**: Baseline linear model
- **XGBoost (XGB)**: Gradient boosting trees  
- **Random Forest (RF)**: Ensemble decision trees

All models evaluated with:
- LOMO cross-validation (4 folds)
- Weekly evaluation windows (weeks 2-12)
- Student-clustered bootstrap CI (B=5000)
- Isotonic calibration per model/week

## Citation

```bibtex
@software{nguyen2024oulad,
  title = {OULAD Leakage-Free Benchmark},
  author = {Nguyen, Trung Kiet},
  year = {2024},
  url = {https://github.com/nguyentrungkiet/oulad-leakage-free-benchmark}
}
```

## License

MIT License - see LICENSE file for details.

Note: This applies to the code only. Artifacts on Zenodo are provided "For academic verification only".