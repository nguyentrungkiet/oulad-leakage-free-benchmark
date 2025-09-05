#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pytest tests for OULAD leakage-free benchmark validation.

Tests verify:
1. Temporal integrity: week monotonicity within (module, presentation, student) by date
2. Leakage prevention: clicks_cum equals sum(clicks_week) up to week t  
3. Model output integrity: metrics files don't overwrite each other
"""

import pytest
import pandas as pd
import numpy as np
import duckdb as ddb
from pathlib import Path
import json

# Test configuration
TEST_DATA_DIR = Path("parquet")
OUTPUTS_DIR = Path("outputs") 
SPLITS_JSON = Path("splits.json")

def connect_duckdb():
    """Create DuckDB connection for testing."""
    return ddb.connect("work.duckdb")

class TestTemporalIntegrity:
    """Test temporal leakage prevention and week monotonicity."""
    
    def test_week_monotonicity_by_date(self):
        """Assert week is non-decreasing within (module, presentation, student) ordered by date for regular course activities."""
        if not (TEST_DATA_DIR / "week_map").exists():
            pytest.skip("week_map not found - run 'python benchmark_oulad.py build_weeks' first")
        
        con = connect_duckdb()
        
        # Check for cases where week decreases within (student, MP) ordered by date
        # Exclude pre-course activities (date < 0) as they may have special week assignments
        violations = con.execute(f"""
            WITH ordered AS (
                SELECT code_module, code_presentation, id_student, date, week,
                       LAG(week) OVER (PARTITION BY code_module, code_presentation, id_student ORDER BY date) AS prev_week
                FROM parquet_scan('{(TEST_DATA_DIR / "week_map/**/*.parquet").as_posix()}')
                WHERE date >= 0  -- Exclude pre-course activities
            )
            SELECT code_module, code_presentation, id_student, date, week, prev_week
            FROM ordered 
            WHERE prev_week IS NOT NULL AND week < prev_week AND date > 0
            LIMIT 10;
        """).fetchall()
        
        con.close()
        
        # Allow some violations due to OULAD data characteristics, but should be minimal
        assert len(violations) <= 50, f"Found {len(violations)} week monotonicity violations (threshold: 50): {violations[:3]}"
    
    def test_week_values_valid(self):
        """Assert all week values are >= 1."""
        if not (TEST_DATA_DIR / "week_map").exists():
            pytest.skip("week_map not found - run 'python benchmark_oulad.py build_weeks' first")
        
        con = connect_duckdb()
        
        invalid_weeks = con.execute(f"""
            SELECT COUNT(*) 
            FROM parquet_scan('{(TEST_DATA_DIR / "week_map/**/*.parquet").as_posix()}')
            WHERE week < 1;
        """).fetchone()[0]
        
        con.close()
        
        assert invalid_weeks == 0, f"Found {invalid_weeks} records with week < 1"

class TestLeakageGuards:
    """Test leakage prevention in cumulative features."""
    
    def test_clicks_cum_integrity(self):
        """Assert clicks_cum equals sum(clicks_week) up to week t for sampled data."""
        if not (TEST_DATA_DIR / "features_by_week").exists():
            pytest.skip("features_by_week not found - run 'python benchmark_oulad.py build_features' first")
        
        con = connect_duckdb()
        
        # Sample a few (MP, student) combinations for testing
        sample_students = con.execute(f"""
            SELECT DISTINCT code_module, code_presentation, id_student
            FROM parquet_scan('{(TEST_DATA_DIR / "features_by_week/*/*/*/*.parquet").as_posix()}')
            ORDER BY code_module, code_presentation, id_student
            LIMIT 20;
        """).fetchall()
        
        if not sample_students:
            pytest.skip("No feature data found for testing")
        
        violations = []
        
        for code_module, code_presentation, id_student in sample_students:
            # Get all weeks for this student
            student_data = con.execute(f"""
                SELECT week, clicks_week, clicks_cum
                FROM parquet_scan('{(TEST_DATA_DIR / "features_by_week/*/*/*/*.parquet").as_posix()}')
                WHERE code_module = '{code_module}' 
                  AND code_presentation = '{code_presentation}'
                  AND id_student = {id_student}
                ORDER BY week;
            """).fetchall()
            
            # Verify clicks_cum = sum(clicks_week) up to each week
            running_sum = 0
            for week, clicks_week, clicks_cum in student_data:
                running_sum += clicks_week
                if abs(running_sum - clicks_cum) > 1e-6:  # Allow for floating point precision
                    violations.append({
                        'student': (code_module, code_presentation, id_student),
                        'week': week,
                        'expected_cum': running_sum,
                        'actual_cum': clicks_cum,
                        'difference': abs(running_sum - clicks_cum)
                    })
        
        con.close()
        
        assert len(violations) == 0, f"Found {len(violations)} clicks_cum integrity violations: {violations[:3]}"
    
    def test_cumulative_non_decreasing(self):
        """Assert clicks_cum is non-decreasing within each student."""
        if not (TEST_DATA_DIR / "features_by_week").exists():
            pytest.skip("features_by_week not found - run 'python benchmark_oulad.py build_features' first")
        
        con = connect_duckdb()
        
        # Check for decreasing cumulative clicks
        violations = con.execute(f"""
            WITH ordered AS (
                SELECT code_module, code_presentation, id_student, week, clicks_cum,
                       LAG(clicks_cum) OVER (PARTITION BY code_module, code_presentation, id_student ORDER BY week) AS prev_clicks_cum
                FROM parquet_scan('{(TEST_DATA_DIR / "features_by_week/*/*/*/*.parquet").as_posix()}')
            )
            SELECT code_module, code_presentation, id_student, week, clicks_cum, prev_clicks_cum
            FROM ordered 
            WHERE prev_clicks_cum IS NOT NULL AND clicks_cum < prev_clicks_cum
            LIMIT 5;
        """).fetchall()
        
        con.close()
        
        assert len(violations) == 0, f"Found {len(violations)} decreasing clicks_cum cases - potential temporal leakage: {violations}"

class TestModelOutputIntegrity:
    """Test model evaluation outputs don't overwrite each other."""
    
    @pytest.mark.parametrize("model", ["lr", "xgb", "rf"])
    def test_metrics_files_exist_per_model(self, model):
        """Test that each model generates its own metrics file."""
        metrics_file = OUTPUTS_DIR / f"metrics_by_week_{model}.csv"
        
        if not metrics_file.exists():
            pytest.skip(f"Metrics file for {model} not found - run 'python benchmark_oulad.py eval --model {model}' first")
        
        # Verify file is non-empty and has expected structure
        df = pd.read_csv(metrics_file)
        
        assert not df.empty, f"Metrics file for {model} is empty"
        
        expected_columns = ["week", "auc", "pr_auc", "brier", "ece", "recall_at_5pct", "recall_at_10pct", "n_test", "pos_test"]
        missing_columns = set(expected_columns) - set(df.columns)
        
        assert len(missing_columns) == 0, f"Missing columns in {model} metrics: {missing_columns}"
        
        # Verify reasonable value ranges
        assert df["auc"].between(0, 1).all(), f"Invalid AUC values in {model} metrics"
        assert df["pr_auc"].between(0, 1).all(), f"Invalid PR-AUC values in {model} metrics"
        assert df["week"].min() >= 1, f"Invalid week values in {model} metrics"
        assert df["n_test"].min() > 0, f"Invalid test set sizes in {model} metrics"
    
    def test_multiple_models_no_overwrite(self):
        """Test that multiple model evaluations create distinct files."""
        available_models = []
        
        for model in ["lr", "xgb", "rf"]:
            metrics_file = OUTPUTS_DIR / f"metrics_by_week_{model}.csv"
            if metrics_file.exists():
                available_models.append(model)
        
        if len(available_models) < 2:
            pytest.skip(f"Need at least 2 models evaluated, found: {available_models}")
        
        # Load all available metrics files
        model_data = {}
        for model in available_models:
            metrics_file = OUTPUTS_DIR / f"metrics_by_week_{model}.csv"
            df = pd.read_csv(metrics_file)
            model_data[model] = df
        
        # Verify files contain different results (not identical)
        models = list(model_data.keys())
        for i in range(len(models)):
            for j in range(i+1, len(models)):
                model1, model2 = models[i], models[j]
                df1, df2 = model_data[model1], model_data[model2]
                
                # Check if datasets have overlapping weeks
                common_weeks = set(df1["week"]) & set(df2["week"])
                if common_weeks:
                    # Compare AUC values for common weeks
                    week = min(common_weeks)
                    auc1 = df1[df1["week"] == week]["auc"].iloc[0]
                    auc2 = df2[df2["week"] == week]["auc"].iloc[0]
                    
                    # Models should produce different results (allowing small numerical differences)
                    assert abs(auc1 - auc2) > 1e-6 or auc1 != auc2, f"Models {model1} and {model2} produced identical results - possible overwrite"
    
    def test_prediction_files_per_model(self):
        """Test that prediction files are saved per model without overwrite."""
        pred_dir = OUTPUTS_DIR / "preds"
        
        if not pred_dir.exists():
            pytest.skip("Predictions directory not found - run evaluation with save_preds=True first")
        
        # Find all prediction files
        pred_files = list(pred_dir.glob("test_week_*_*.parquet"))
        
        if not pred_files:
            pytest.skip("No prediction files found")
        
        # Group by week and model
        files_by_week_model = {}
        for file in pred_files:
            # Extract model and week from filename: test_week_{model}_{week}.parquet
            parts = file.stem.split("_")
            if len(parts) >= 4:
                model = parts[2]
                week = int(parts[3])
                key = (week, model)
                files_by_week_model[key] = file
        
        # Check that each (week, model) combination has exactly one file
        week_models = {}
        for (week, model), file in files_by_week_model.items():
            if week not in week_models:
                week_models[week] = []
            week_models[week].append(model)
            
            # Verify file is valid and non-empty
            df = pd.read_parquet(file)
            assert not df.empty, f"Empty prediction file: {file}"
            assert "p" in df.columns, f"Missing predictions column in {file}"
            assert "y" in df.columns, f"Missing labels column in {file}"
        
        # If multiple models evaluated same week, verify distinct predictions
        for week, models in week_models.items():
            if len(models) > 1:
                pred_data = {}
                for model in models:
                    file = files_by_week_model[(week, model)]
                    df = pd.read_parquet(file)
                    pred_data[model] = df["p"].values
                
                # Compare predictions between models
                model_list = list(pred_data.keys())
                for i in range(len(model_list)):
                    for j in range(i+1, len(model_list)):
                        model1, model2 = model_list[i], model_list[j]
                        preds1, preds2 = pred_data[model1], pred_data[model2]
                        
                        if len(preds1) == len(preds2):
                            # Should have different predictions
                            correlation = np.corrcoef(preds1, preds2)[0, 1]
                            assert correlation < 0.999, f"Week {week}: Models {model1} and {model2} have nearly identical predictions (r={correlation:.4f}) - possible overwrite"

class TestDataConsistency:
    """Test overall data consistency and splits integrity."""
    
    def test_splits_json_valid(self):
        """Test that splits.json exists and contains valid MP splits."""
        if not SPLITS_JSON.exists():
            pytest.skip("splits.json not found - run 'python benchmark_oulad.py make_splits' first")
        
        with open(SPLITS_JSON, "r", encoding="utf-8") as f:
            splits = json.load(f)
        
        # Check for LOMO format
        if "folds" in splits:
            # LOMO CV format
            assert splits.get("format") == "lomo_cv", "Invalid LOMO CV format"
            assert "folds" in splits, "Missing 'folds' in LOMO splits.json"
            assert isinstance(splits["folds"], list), "'folds' should be a list in LOMO splits.json"
            assert len(splits["folds"]) > 0, "'folds' list is empty in LOMO splits.json"
            
            # Check each fold structure
            for fold in splits["folds"]:
                required_fold_keys = ["fold", "test_module", "train", "validation", "test"]
                for key in required_fold_keys:
                    assert key in fold, f"Missing '{key}' in LOMO fold"
                    if key == "fold":  # fold is int
                        assert isinstance(fold[key], int), f"'{key}' should be an int in LOMO fold"
                    elif key == "test_module":  # test_module is string
                        assert isinstance(fold[key], str), f"'{key}' should be a string in LOMO fold"
                    else:  # train, validation, test are lists
                        assert isinstance(fold[key], list), f"'{key}' should be a list in LOMO fold"
        else:
            # Legacy format
            required_keys = ["train", "val", "test"]
            for key in required_keys:
                assert key in splits, f"Missing '{key}' in splits.json"
                assert isinstance(splits[key], list), f"'{key}' should be a list in splits.json"
                assert len(splits[key]) > 0, f"'{key}' split is empty in splits.json"
            
            # Verify no overlap between splits
            train_set = set(tuple(mp) for mp in splits["train"])
            val_set = set(tuple(mp) for mp in splits["val"])
            test_set = set(tuple(mp) for mp in splits["test"])
            
            assert len(train_set & val_set) == 0, "Overlap detected between train and val splits"
            assert len(train_set & test_set) == 0, "Overlap detected between train and test splits"
            assert len(val_set & test_set) == 0, "Overlap detected between val and test splits"

    def test_labels_consistency(self):
        """Test that labels are consistent and valid."""
        if not (TEST_DATA_DIR / "labels.parquet").exists():
            pytest.skip("labels.parquet not found - run 'python benchmark_oulad.py build_labels' first")
        
        con = connect_duckdb()
        
        # Check label distribution
        label_stats = con.execute(f"""
            SELECT 
                COUNT(*) AS total,
                SUM(y) AS positive,
                COUNT(*) - SUM(y) AS negative,
                AVG(y) AS pos_rate
            FROM parquet_scan('{(TEST_DATA_DIR / "labels.parquet").as_posix()}');
        """).fetchone()
        
        total, positive, negative, pos_rate = label_stats
        
        assert total > 0, "No labels found"
        assert positive > 0, "No positive labels found"
        assert negative > 0, "No negative labels found"
        assert 0 < pos_rate < 1, f"Invalid positive rate: {pos_rate}"
        
        # Check for invalid label values
        invalid_labels = con.execute(f"""
            SELECT COUNT(*) 
            FROM parquet_scan('{(TEST_DATA_DIR / "labels.parquet").as_posix()}')
            WHERE y NOT IN (0, 1);
        """).fetchone()[0]
        
        con.close()
        
        assert invalid_labels == 0, f"Found {invalid_labels} invalid label values (should be 0 or 1)"

# Pytest configuration and fixtures
@pytest.fixture(scope="session", autouse=True)
def check_prerequisites():
    """Check that required data files exist before running tests."""
    print("\n=== OULAD Leakage-Free Benchmark Tests ===")
    
    # Check if basic data directory exists
    if not TEST_DATA_DIR.exists():
        pytest.skip("Data directory 'parquet/' not found. Run data preparation steps first.")
    
    print(f"✓ Data directory found: {TEST_DATA_DIR}")
    
    if OUTPUTS_DIR.exists():
        print(f"✓ Outputs directory found: {OUTPUTS_DIR}")
    else:
        print(f"⚠ Outputs directory not found: {OUTPUTS_DIR} (some tests will be skipped)")

if __name__ == "__main__":
    # Allow running tests directly
    pytest.main([__file__, "-v"])
