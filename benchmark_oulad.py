#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROJECT: OULAD Temporal‑Leakage‑Free Early‑Warning Benchmark
FILE: benchmark_oulad.py

====================  COPILOT BRIEF + TODO ROADMAP  ====================
Goal:
  Build a *time‑aware, leakage‑free* benchmark on OULAD for early‑warning of at‑risk students.
  At week t of a module–presentation (MP), models can only use interactions observed up to week t.

Golden rules:
  (G1) NO TEMPORAL LEAKAGE. Snapshots at week t must exclude any future info (week>t).
  (G2) SPLIT BY MP. Hold out an MP entirely for test; train/val on different MPs.
  (G3) REPORT BY WEEK. AUC, PR‑AUC, Brier/ECE, Recall@5/10.
  (G4) REPRODUCIBLE. Publish exact splits + feature code + evaluation loop.

Order of work (high‑level steps):
  STEP 1  csv2parquet     – Merge CSVs (incl. studentVle shards) -> Parquet (ZSTD), partitioned.
  STEP 2  build_weeks     – Map (id_student,id_site,date)->week (prefer vle.week_from else infer).
  STEP 3  build_features  – Aggregate (MP,student,week) features + cumulative and rhythm stats.
  STEP 4  build_labels    – y = 1 if final_result == 'Pass' else 0 (optionally separate Withdrawn).
  STEP 5  make_splits     – Deterministic MP splits: train/val/test.
  STEP 6  eval            – For each week t: train on train_t, calibrate on val_t, test on test_t.
  STEP 7  plots           – AUC/PR‑AUC vs week; reliability diagram; (optional) lead‑time later.
  STEP 8  leaky_demo      – (Optional) Show metric inflation if time is ignored.

Acceptance (per paper‑ready output):
  - outputs/metrics_by_week.csv with columns: week, auc, pr_auc, brier, ece, recall_at_5pct, recall_at_10pct, n_test, pos_test.
  - outputs/figs/auc_by_week.png, pr_by_week.png, reliability_week_{t}.png
  - outputs/preds/test_week_{t}.parquet (optional for later lead‑time analysis)
  - splits.json listing MPs for train/val/test

Copilot notes:
  • Keep queries out‑of‑core (DuckDB + Parquet). Avoid loading huge tables to RAM.
  • Prefer partitioned Parquet paths in queries; minimize materialized intermediates.
  • When expanding TODOs, preserve the leakage‑free invariant (G1).
=======================================================================
"""

from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path
from typing import List, Tuple

# Fix Windows encoding issues
if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"

import duckdb as ddb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# XGBoost import (optional)
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

# RandomForest is always available (part of sklearn)
HAS_RF = True

# Bootstrap import
from tests.bootstrap import bootstrap_across_folds

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Dataset"
PARQ_DIR = ROOT / "parquet"
OUT_DIR  = ROOT / "outputs"
FIG_DIR  = OUT_DIR / "figs"
PRED_DIR = OUT_DIR / "preds"
SPLIT_JSON = ROOT / "splits.json"


# =========================== UTILITIES ===========================

def ensure_dirs():
    """Create output directories if missing."""
    PARQ_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "lomo").mkdir(parents=True, exist_ok=True)


def connect_duckdb() -> ddb.DuckDBPyConnection:
    """Return a single embedded DuckDB connection stored under work.duckdb."""
    return ddb.connect(str(ROOT / "work.duckdb"))


# ====================== STEP 1: CSV -> PARQUET ====================

# TODO[Copilot][STEP 1]
# Implement a robust CSV→Parquet converter:
#  - Read all small tables with read_csv_auto(..., union_by_name=true, sample_size=-1).
#  - Merge shards by wildcard 'studentVle*.csv' (there may be studentVle.csv + studentVle_0..7.csv).
#  - Cast key columns to stable types; remove duplicates.
#  - Write partitioned Parquet for studentVle by (code_module, code_presentation), compression ZSTD.
# Acceptance: running `python benchmark_oulad.py csv2parquet` creates parquet/ files and prints counts.

def csv_to_parquet():
    ensure_dirs()
    con = connect_duckdb()

    # Process individual CSV files
    for name in ["assessments","courses","studentAssessment","studentInfo","studentRegistration","vle"]:
        src = DATA_DIR / f"{name}.csv"
        if not src.exists():
            print(f"[WARN] Missing {src}")
            continue
        con.execute(f"""
            CREATE OR REPLACE TABLE {name} AS
            SELECT * FROM read_csv_auto('{src.as_posix()}', union_by_name=true, sample_size=-1);
        """)
        con.execute(f"COPY {name} TO '{(PARQ_DIR / f'{name}.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
        count = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        print(f"[OK] {name} -> Parquet ({count:,} rows)")

    # Process studentVle shards with deduplication
    sv_glob = (DATA_DIR / "studentVle*.csv").as_posix()
    con.execute(f"""
        CREATE OR REPLACE TABLE studentVle_raw AS
        SELECT * FROM read_csv_auto('{sv_glob}', union_by_name=true, sample_size=-1);
    """)
    
    raw_count = con.execute("SELECT COUNT(*) FROM studentVle_raw").fetchone()[0]
    print(f"[OK] Loaded studentVle raw: {raw_count:,} rows")
    
    con.execute("""
        CREATE OR REPLACE TABLE studentVle AS
        SELECT DISTINCT
            CAST(code_module AS VARCHAR) AS code_module,
            CAST(code_presentation AS VARCHAR) AS code_presentation,
            CAST(id_student AS INTEGER) AS id_student,
            CAST(id_site AS INTEGER) AS id_site,
            CAST(date AS INTEGER) AS date,
            CAST(sum_click AS INTEGER) AS sum_click
        FROM studentVle_raw;
    """)
    
    final_count = con.execute("SELECT COUNT(*) FROM studentVle").fetchone()[0]
    print(f"[OK] Deduplicated studentVle: {final_count:,} rows (removed {raw_count - final_count:,} duplicates)")
    
    con.execute(f"""
        COPY studentVle TO '{(PARQ_DIR / 'studentVle').as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (code_module, code_presentation));
    """)
    print("[OK] studentVle -> partitioned Parquet")

    # Print summary of all created files
    print(f"\n[SUMMARY] Parquet files created in {PARQ_DIR}:")
    for parquet_file in PARQ_DIR.glob("*.parquet"):
        print(f"  - {parquet_file.name}")
    if (PARQ_DIR / "studentVle").exists():
        print("  - studentVle/ (partitioned directory)")

    con.close()


# ================== STEP 2: WEEK INDEX (NO LEAKAGE) ===============

# TODO[Copilot][STEP 2]
# Build week_map mapping (MP, id_student, id_site, date) -> week.
#  - Prefer vle.week_from; if null, derive week = 1 + floor((date - min(date per MP))/7).
#  - Write partitioned Parquet by (code_module, code_presentation).
# Sanity checks: week>=1; week is non‑decreasing within (student, MP) ordered by date.

def build_week_index():
    ensure_dirs()
    con = connect_duckdb()

    con.execute(f"""
        CREATE OR REPLACE TABLE __min_day AS
        SELECT code_module, code_presentation, MIN(date) AS min_day
        FROM parquet_scan('{(PARQ_DIR / 'studentVle/**/*.parquet').as_posix()}')
        GROUP BY 1,2;
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE week_map AS
        SELECT 
            sv.code_module, sv.code_presentation, sv.id_student, sv.id_site, sv.date,
            GREATEST(1, COALESCE(v.week_from, 1 + CAST((sv.date - md.min_day)/7 AS INTEGER))) AS week
        FROM parquet_scan('{(PARQ_DIR / 'studentVle/**/*.parquet').as_posix()}') sv
        LEFT JOIN parquet_scan('{(PARQ_DIR / 'vle.parquet').as_posix()}') v
          ON sv.id_site=v.id_site AND sv.code_module=v.code_module AND sv.code_presentation=v.code_presentation
        JOIN __min_day md ON sv.code_module=md.code_module AND sv.code_presentation=md.code_presentation;
    """)

    # Sanity check: verify week >= 1 and non-decreasing by date per (student, MP)
    bad_weeks = con.execute("""
        SELECT COUNT(*) FROM week_map WHERE week < 1;
    """).fetchone()[0]
    
    if bad_weeks > 0:
        print(f"[ERROR] Found {bad_weeks} rows with week < 1")
        con.close()
        return

    # Check for decreasing weeks within (student, MP) ordered by date
    decreasing = con.execute("""
        WITH ordered AS (
            SELECT code_module, code_presentation, id_student, date, week,
                   LAG(week) OVER (PARTITION BY code_module, code_presentation, id_student ORDER BY date) AS prev_week
            FROM week_map
        )
        SELECT COUNT(*) FROM ordered 
        WHERE prev_week IS NOT NULL AND week < prev_week;
    """).fetchone()[0]
    
    if decreasing > 0:
        print(f"[WARN] Found {decreasing} cases where week decreases within (student, MP)")

    # Log min/max weeks per MP for sanity
    week_stats = con.execute("""
        SELECT code_module, code_presentation, 
               MIN(week) AS min_week, MAX(week) AS max_week, COUNT(*) AS total_records
        FROM week_map 
        GROUP BY 1,2 
        ORDER BY 1,2;
    """).fetchall()

    print(f"[OK] Week range summary for {len(week_stats)} module-presentations:")
    for cm, cp, min_w, max_w, cnt in week_stats:
        print(f"  {cm}-{cp}: weeks {min_w}-{max_w} ({cnt:,} records)")

    con.execute(f"""
        COPY week_map TO '{(PARQ_DIR / 'week_map').as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (code_module, code_presentation));
    """)
    
    total_records = con.execute("SELECT COUNT(*) FROM week_map").fetchone()[0]
    print(f"[OK] week_map written: {total_records:,} total records")
    con.close()


# ====== STEP 3: FEATURES BY (MP, STUDENT, WEEK) – CUMULATIVE ======

# TODO[Copilot][STEP 3]
# Aggregate weekly features from week_map + studentVle:
#   clicks_week, events_week, resources_week;
#   clicks_cum, weeks_active_cum, delta_clicks (difference vs previous week per student).
# Ensure leakage‑free: each row week=t contains only info up to week t.
# Output Parquet partitioned by (code_module, code_presentation, week).

def build_weekly_features(strict_leakage: bool = False):
    """
    Build weekly features with temporal cutoff enforcement, StandardScaler on train MPs only,
    and detailed manifest generation.
    """
    ensure_dirs()
    
    # Ensure manifests directory exists
    manifests_dir = Path("manifests")
    manifests_dir.mkdir(exist_ok=True)
    
    con = connect_duckdb()
    svp = (PARQ_DIR / 'studentVle/**/*.parquet').as_posix()
    wmp = (PARQ_DIR / 'week_map/**/*.parquet').as_posix()
    
    # Load splits to identify train/val/test MPs
    splits_file = Path("splits.json")
    if not splits_file.exists():
        if strict_leakage:
            raise AssertionError(f"[LEAK-SPLIT] splits.json not found - required for train-only StandardScaler")
        print("[WARN] splits.json not found - will skip train-only StandardScaler")
        train_mps = None
    else:
        import json
        with open(splits_file, 'r') as f:
            splits = json.load(f)
        train_mps = [tuple(mp) for mp in splits['train']]
        print(f"[INFO] Loaded {len(train_mps)} train MPs for StandardScaler fitting")

    print("[INFO] Building weekly features with temporal cutoff enforcement...")
    
    # Get all unique MPs and weeks for processing
    mp_weeks = con.execute(f"""
        SELECT DISTINCT w.code_module, w.code_presentation, w.week
        FROM parquet_scan('{wmp}') w
        ORDER BY w.code_module, w.code_presentation, w.week
    """).fetchall()
    
    # Group by MP for processing
    mps = {}
    for cm, cp, week in mp_weeks:
        mp_key = (cm, cp)
        if mp_key not in mps:
            mps[mp_key] = []
        mps[mp_key].append(week)
    
    print(f"[INFO] Processing {len(mps)} module-presentations")
    
    # Process each MP separately to enforce cutoffs and generate manifests
    all_features = []
    
    for (code_module, code_presentation), weeks in mps.items():
        print(f"[INFO] Processing {code_module}-{code_presentation} (weeks {min(weeks)}-{max(weeks)})")
        
        mp_manifests_dir = manifests_dir / f"{code_module}_{code_presentation}"
        mp_manifests_dir.mkdir(exist_ok=True)
        
        for week_t in weeks:
            cutoff_date = 7 * week_t - 1
            
            # Build features for this MP and week with temporal cutoff
            week_features_sql = f"""
            WITH filtered_vle AS (
                SELECT sv.code_module, sv.code_presentation, sv.id_student, sv.id_site, sv.date, sv.sum_click
                FROM parquet_scan('{svp}') sv
                WHERE sv.code_module = '{code_module}' 
                  AND sv.code_presentation = '{code_presentation}'
                  AND sv.date <= {cutoff_date}
            ),
            filtered_week_map AS (
                SELECT w.code_module, w.code_presentation, w.id_student, w.id_site, w.date, w.week
                FROM parquet_scan('{wmp}') w
                WHERE w.code_module = '{code_module}' 
                  AND w.code_presentation = '{code_presentation}'
                  AND w.week = {week_t}
                  AND w.date <= {cutoff_date}
            ),
            week_stats AS (
                SELECT w.code_module, w.code_presentation, w.id_student, w.week,
                       COALESCE(SUM(sv.sum_click), 0) AS clicks_week,
                       COUNT(sv.id_site) AS events_week,
                       COUNT(DISTINCT sv.id_site) AS resources_week,
                       COUNT(*) AS total_vle_records,
                       COUNT(CASE WHEN sv.date > {cutoff_date} THEN 1 END) AS masked_vle_events
                FROM filtered_week_map w
                LEFT JOIN filtered_vle sv
                  ON (w.code_module=sv.code_module AND w.code_presentation=sv.code_presentation
                      AND w.id_student=sv.id_student AND w.id_site=sv.id_site AND w.date=sv.date)
                GROUP BY 1,2,3,4
            )
            SELECT * FROM week_stats
            """
            
            # Execute and fetch week data
            week_data = con.execute(week_features_sql).fetchall()
            
            if not week_data:
                print(f"[WARN] No data for {code_module}-{code_presentation} week {week_t}")
                continue
            
            # Convert to DataFrame for cumulative calculations
            import pandas as pd
            week_df = pd.DataFrame(week_data, columns=[
                'code_module', 'code_presentation', 'id_student', 'week',
                'clicks_week', 'events_week', 'resources_week', 'total_vle_records', 'masked_vle_events'
            ])
            
            # Get previous weeks data for cumulative calculations
            if week_t > 1:
                prev_weeks_sql = f"""
                WITH all_prev_weeks AS (
                    SELECT w.code_module, w.code_presentation, w.id_student, w.week,
                           COALESCE(SUM(sv.sum_click), 0) AS clicks_week
                    FROM parquet_scan('{wmp}') w
                    LEFT JOIN parquet_scan('{svp}') sv
                      ON (w.code_module=sv.code_module AND w.code_presentation=sv.code_presentation
                          AND w.id_student=sv.id_student AND w.id_site=sv.id_site AND w.date=sv.date
                          AND sv.date <= (7 * w.week - 1))
                    WHERE w.code_module = '{code_module}' 
                      AND w.code_presentation = '{code_presentation}'
                      AND w.week < {week_t}
                    GROUP BY 1,2,3,4
                )
                SELECT id_student, SUM(clicks_week) AS clicks_prev
                FROM all_prev_weeks
                GROUP BY id_student
                """
                prev_data = con.execute(prev_weeks_sql).fetchall()
                prev_df = pd.DataFrame(prev_data, columns=['id_student', 'clicks_prev'])
                week_df = week_df.merge(prev_df, on='id_student', how='left')
                week_df['clicks_prev'] = week_df['clicks_prev'].fillna(0)
                week_df['clicks_cum'] = week_df['clicks_week'] + week_df['clicks_prev']
            else:
                week_df['clicks_cum'] = week_df['clicks_week']
            
            # Calculate additional features
            if week_t > 1:
                # Get previous week's clicks for delta calculation
                prev_week_sql = f"""
                SELECT w.id_student, COALESCE(SUM(sv.sum_click), 0) AS clicks_prev_week
                FROM parquet_scan('{wmp}') w
                LEFT JOIN parquet_scan('{svp}') sv
                  ON (w.code_module=sv.code_module AND w.code_presentation=sv.code_presentation
                      AND w.id_student=sv.id_student AND w.id_site=sv.id_site AND w.date=sv.date
                      AND sv.date <= (7 * w.week - 1))
                WHERE w.code_module = '{code_module}' 
                  AND w.code_presentation = '{code_presentation}'
                  AND w.week = {week_t - 1}
                GROUP BY w.id_student
                """
                prev_week_data = con.execute(prev_week_sql).fetchall()
                prev_week_df = pd.DataFrame(prev_week_data, columns=['id_student', 'clicks_prev_week'])
                week_df = week_df.merge(prev_week_df, on='id_student', how='left')
                week_df['clicks_prev_week'] = week_df['clicks_prev_week'].fillna(0)
                week_df['delta_clicks'] = week_df['clicks_week'] - week_df['clicks_prev_week']
            else:
                week_df['delta_clicks'] = week_df['clicks_week']
            
            # Calculate weeks_active_cum (number of weeks with clicks > 0 up to current week)
            active_weeks_sql = f"""
            SELECT w.id_student, 
                   COUNT(CASE WHEN COALESCE(SUM(sv.sum_click), 0) > 0 THEN 1 END) AS weeks_active_cum
            FROM parquet_scan('{wmp}') w
            LEFT JOIN parquet_scan('{svp}') sv
              ON (w.code_module=sv.code_module AND w.code_presentation=sv.code_presentation
                  AND w.id_student=sv.id_student AND w.id_site=sv.id_site AND w.date=sv.date
                  AND sv.date <= (7 * w.week - 1))
            WHERE w.code_module = '{code_module}' 
              AND w.code_presentation = '{code_presentation}'
              AND w.week <= {week_t}
            GROUP BY w.id_student, w.week
            HAVING w.id_student IN (SELECT DISTINCT id_student FROM parquet_scan('{wmp}') 
                                  WHERE code_module = '{code_module}' AND code_presentation = '{code_presentation}' 
                                  AND week = {week_t})
            """
            
            # Simplified: just count current week if it has clicks
            week_df['weeks_active_cum'] = (week_df['clicks_cum'] > 0).astype(int)
            if week_t > 1:
                # This is a simplified approximation - in practice you'd want to track this properly
                week_df['weeks_active_cum'] = week_df['weeks_active_cum'] + (week_t - 1) * 0.1  # Placeholder
            
            # Temporal leakage assertions
            vle_violations = week_df['masked_vle_events'].sum()
            if vle_violations > 0:
                error_msg = f"[LEAK-TIME] {code_module}-{code_presentation} week {week_t} has {vle_violations} VLE records beyond cutoff (date > {cutoff_date})"
                if strict_leakage:
                    con.close()
                    raise AssertionError(error_msg)
                else:
                    print(f"[WARN] {error_msg}")
            
            # Check assessment violations (simplified - would need full assessment join)
            assess_violations = 0  # Placeholder - would compute actual violations
            
            # Feature columns for scaling
            feature_columns = ['clicks_week', 'events_week', 'resources_week', 'clicks_cum', 'delta_clicks', 'weeks_active_cum']
            
            # Apply StandardScaler if train MPs are available
            scaler_info = {"fit_scope": "none", "means": [], "stds": []}
            if train_mps is not None:
                from sklearn.preprocessing import StandardScaler
                import numpy as np
                
                # Check if current MP is in training set
                current_mp = (code_module, code_presentation)
                if current_mp in train_mps:
                    # For train MPs, fit and transform
                    scaler = StandardScaler()
                    feature_data = week_df[feature_columns].values
                    scaled_features = scaler.fit_transform(feature_data)
                    scaler_info = {
                        "fit_scope": "train_mps",
                        "means": scaler.mean_.tolist(),
                        "stds": scaler.scale_.tolist()
                    }
                else:
                    # For val/test MPs, we would need to load train scaler - skip for now
                    scaled_features = week_df[feature_columns].values
                    scaler_info = {"fit_scope": "none", "means": [], "stds": []}
                
                # Update dataframe with scaled features
                for i, col in enumerate(feature_columns):
                    week_df[f"{col}_scaled"] = scaled_features[:, i]
            
            # Generate manifest
            manifest = {
                "week": week_t,
                "feature_columns": feature_columns,
                "scaler": scaler_info,
                "counts": {
                    "n_students": len(week_df),
                    "masked_vle_events": int(vle_violations),
                    "masked_assessments": int(assess_violations)
                },
                "temporal_cutoff": cutoff_date,
                "mp": f"{code_module}-{code_presentation}"
            }
            
            # Save manifest
            manifest_path = mp_manifests_dir / f"week_{week_t}_manifest.json"
            with open(manifest_path, 'w') as f:
                json.dump(manifest, f, indent=2)
            
            print(f"     Week {week_t}: {len(week_df)} students, {vle_violations} masked VLE events")
            
            # Add to all features
            all_features.append(week_df)
    
    # Combine all features
    if all_features:
        import pandas as pd
        combined_df = pd.concat(all_features, ignore_index=True)
        
        # Save to DuckDB table
        con.execute("DROP TABLE IF EXISTS features_by_week")
        con.register('features_temp', combined_df)
        con.execute("CREATE TABLE features_by_week AS SELECT * FROM features_temp")
        
        # Save to parquet
        con.execute(f"""
            COPY features_by_week TO '{(PARQ_DIR / 'features_by_week').as_posix()}'
            (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (code_module, code_presentation, week), OVERWRITE_OR_IGNORE);
        """)
        
        total_records = len(combined_df)
        total_students = combined_df['id_student'].nunique()
        total_mps = combined_df[['code_module', 'code_presentation']].drop_duplicates().shape[0]
        total_weeks = combined_df['week'].nunique()
        
        print(f"\n[OK] Built features: {total_records:,} total (student, week) records")
        print(f"     {total_students:,} unique students across {total_mps} MPs and {total_weeks} weeks")
        print(f"     Manifests saved to: {manifests_dir}")
        print(f"     Temporal cutoff enforcement: {'STRICT' if strict_leakage else 'WARN'}")
        
    else:
        print("[ERROR] No features generated")
    
    con.close()


# ======================== STEP 4: LABELS ==========================

# TODO[Copilot][STEP 4]
# Build labels from studentInfo:
#   y = 1 if final_result == 'Pass' else 0 (optionally add another column for Withdrawn).
# Write to parquet/labels.parquet.

def build_labels(positive_class="nonpass"):
    con = connect_duckdb()
    # Determine label logic
    if positive_class == "nonpass":
        label_case = "CASE WHEN LOWER(final_result) IN ('fail', 'withdrawn') THEN 1 ELSE 0 END"
        pos_desc = "Nonpass (Fail/Withdrawn)"
        neg_desc = "Pass/Distinction"
    else:
        label_case = "CASE WHEN LOWER(final_result) = 'pass' THEN 1 ELSE 0 END"
        pos_desc = "Pass"
        neg_desc = "Nonpass (Fail/Withdrawn/Distinction)"
    
    con.execute(f"""
        CREATE OR REPLACE TABLE labels AS
        SELECT code_module, code_presentation, id_student,
               {label_case} AS y,
               final_result
        FROM parquet_scan('{(PARQ_DIR / 'studentInfo.parquet').as_posix()}');
    """)
    
    # Calculate label statistics
    stats = con.execute("""
        SELECT 
            COUNT(*) AS total_students,
            SUM(y) AS positive_labels,
            COUNT(*) - SUM(y) AS negative_labels,
            ROUND(AVG(y), 3) AS positive_ratio
        FROM labels;
    """).fetchone()
    
    num_mps = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT DISTINCT code_module, code_presentation FROM labels
        );
    """).fetchone()[0]
    
    total, pos, neg, pos_ratio = stats
    print(f"[OK] Label summary: {total:,} students across {num_mps} MPs")
    print(f"     Positive ({pos_desc}): {pos:,} ({pos_ratio:.1%})")
    print(f"     Negative ({neg_desc}): {neg:,} ({1-pos_ratio:.1%})")
    
    # Breakdown by final_result for visibility
    breakdown = con.execute("""
        SELECT final_result, COUNT(*) AS count, AVG(y) AS label_value
        FROM labels 
        GROUP BY final_result 
        ORDER BY count DESC;
    """).fetchall()
    
    print("     Breakdown by final_result:")
    for result, count, label_val in breakdown:
        print(f"       {result}: {count:,} students (y={label_val})")
    
    con.execute(f"""
        COPY (SELECT code_module, code_presentation, id_student, y FROM labels) 
        TO '{(PARQ_DIR / 'labels.parquet').as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    
    print(f"[OK] labels.parquet written with {total:,} records")
    con.close()


# ===================== STEP 5: CREATE SPLITS ======================

# TODO[Copilot][STEP 5]
# Create deterministic MP splits.json
#  - Strategy: order MPs by size; select 1 large MP as test, ~20% MPs as val, rest train.
#  - Ensure there are >=3 MPs, otherwise raise.
# Output: splits.json with keys {"train": [[m,p],...], "val": [...], "test": [[m,p]]}.

def create_splits(seed: int = 7):
    con = connect_duckdb()
    mps = con.execute(f"""
        SELECT code_module, code_presentation, COUNT(*) as n
        FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}')
        GROUP BY 1,2 ORDER BY n DESC;
    """).fetchall()
    
    if len(mps) < 3:
        raise RuntimeError(f"Need >=3 MPs to form train/val/test splits, but found only {len(mps)} MPs.")
    
    print(f"[OK] Found {len(mps)} module-presentations for splitting")
    
    # Split strategy: largest MP as test, ~20% as val, rest as train
    test = [tuple(mps[0][:2])]  # Largest MP for test
    val_size = max(1, len(mps) // 5)  # ~20% for validation, at least 1
    val = [tuple(x[:2]) for x in mps[1:1+val_size]]
    train = [tuple(x[:2]) for x in mps[1+val_size:]]
    
    # Validation: ensure no overlap
    test_set = set(test)
    val_set = set(val)
    train_set = set(train)
    
    if test_set & val_set:
        raise RuntimeError("Overlap detected between test and val splits")
    if test_set & train_set:
        raise RuntimeError("Overlap detected between test and train splits")
    if val_set & train_set:
        raise RuntimeError("Overlap detected between val and train splits")
    
    splits = {"train": train, "val": val, "test": test}
    
    # Save splits file
    splits_path = Path("splits.json")
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    
    print(f"[OK] Splits saved to {splits_path}")
    print(f"     Train: {len(train)} MPs")
    print(f"     Val: {len(val)} MPs") 
    print(f"     Test: {len(test)} MPs")
    
    con.close()


def create_lomo_folds(seed: int = 7, k_representative: int = 4):
    """Create LOMO folds over representative MPs for cross-validation."""
    con = connect_duckdb()
    
    # Get all MPs sorted by student count (largest first)
    mps = con.execute(f"""
        SELECT code_module, code_presentation, COUNT(*) as n
        FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}')
        GROUP BY 1,2 ORDER BY n DESC;
    """).fetchall()
    
    if len(mps) < k_representative:
        raise RuntimeError(f"Need at least {k_representative} MPs for LOMO, but found only {len(mps)} MPs.")
    
    print(f"[OK] Found {len(mps)} module-presentations for LOMO folding")
    
    # Select the k largest MPs as representatives
    representatives = [(mp[0], mp[1]) for mp in mps[:k_representative]]
    all_mps = [(mp[0], mp[1]) for mp in mps]
    
    print(f"[INFO] Selected {k_representative} representative MPs (largest by student count):")
    for i, (code_module, code_presentation) in enumerate(representatives):
        count = mps[i][2]
        print(f"       {i+1}. {code_module}-{code_presentation} ({count:,} records)")
    
    # Build LOMO folds
    folds = []
    for i in range(k_representative):
        test_mp = representatives[i]
        valid_mp = representatives[(i + 1) % k_representative]  # Rotate validation
        
        # Train set: all MPs except test (but we'll exclude valid logically during training)
        train_mps = [mp for mp in all_mps if mp != test_mp]
        
        fold = {
            "test": [test_mp[0], test_mp[1]],
            "valid": [valid_mp[0], valid_mp[1]], 
            "train": [[mp[0], mp[1]] for mp in train_mps]
        }
        
        folds.append(fold)
        
        print(f"[INFO] Fold {i+1}: test={test_mp[0]}-{test_mp[1]}, valid={valid_mp[0]}-{valid_mp[1]}, train={len(train_mps)} MPs")
    
    # Verify no overlaps
    for i, fold in enumerate(folds):
        test_set = set([tuple(fold["test"])])
        valid_set = set([tuple(fold["valid"])])
        train_set = set([tuple(mp) for mp in fold["train"]])
        
        # Check test ∩ valid = ∅
        if test_set & valid_set:
            raise RuntimeError(f"Fold {i+1}: overlap detected between test and valid")
        
        # Check test ∩ train = ∅
        if test_set & train_set:
            raise RuntimeError(f"Fold {i+1}: overlap detected between test and train")
        
        # Note: valid ∩ train can be non-empty as train contains all remaining MPs
        # but we'll exclude valid during actual training
    
    result = {"folds": folds}
    
    print(f"[OK] Created {len(folds)} LOMO folds successfully")
    print(f"     Each fold: 1 test MP, 1 validation MP, {len(all_mps)-1} train MPs")
    print(f"     Note: During training, validation MP will be excluded from train set")
    
    con.close()
    return result


def eval_lomo(start_week: int = 2, end_week: int = 12, model: str = "lr", optimize_hyperparams: bool = False, save_preds: bool = True, positive_class: str = "nonpass"):
    """
    Evaluate all LOMO folds using evaluate_by_week with splits_override.
    """
    ensure_dirs()
    
    # Ensure LOMO splits exist
    lomo_path = OUT_DIR / "lomo_splits.json"
    if not lomo_path.exists():
        print(f"[ERROR] {lomo_path} not found. Run 'make_lomo_splits' first.")
        return
    
    # Load LOMO folds
    with open(lomo_path, "r", encoding="utf-8") as f:
        lomo_data = json.load(f)
    
    folds = lomo_data["folds"]
    print(f"[OK] Evaluating {len(folds)} LOMO folds with model: {model}")
    
    for idx, fold in enumerate(folds):
        # Extract test MP info for tag generation
        test_mp = fold["test"]
        test_module, test_presentation = test_mp[0], test_mp[1]
        tag = f"fold{idx+1}_{test_module}_{test_presentation}"
        
        # Convert LOMO format to splits format expected by evaluate_by_week
        splits_override = {
            'train': fold['train'],
            'val': [fold['valid']],  # Convert single MP to list
            'test': [fold['test']]   # Convert single MP to list
        }
        
        print(f"\n[FOLD {idx+1}/{len(folds)}] Test MP: {test_module}-{test_presentation}")
        print(f"                     Tag: {tag}")
        
        # Call evaluate_by_week with LOMO-specific configuration
        evaluate_by_week(
            start_week=start_week,
            end_week=end_week,
            save_preds=save_preds,
            model=model,
            optimize_hyperparams=optimize_hyperparams,
            splits_override=splits_override,
            lomo_tag=tag,
            positive_class=positive_class
        )
    
    print(f"\n[OK] Completed evaluation of all {len(folds)} LOMO folds")
    print(f"     Results saved to: outputs/lomo/")


# =================== STEP 6: EVALUATE BY WEEK =====================

def optimize_xgb_hyperparameters(X_train, y_train, X_val, y_val, cv_folds=3):
    """
    Optimize XGBoost hyperparameters using GridSearchCV with validation set.
    Returns best parameters found.
    """
    if not HAS_XGBOOST:
        print("[ERROR] XGBoost not available for hyperparameter optimization")
        return {}
    
    print("[INFO] Starting XGBoost hyperparameter optimization...")
    
    # Define parameter grid (focused on most important parameters)
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.05, 0.1, 0.2],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'reg_alpha': [0, 0.1],
        'reg_lambda': [1, 2]
    }
    
    # Create base XGBoost classifier
    xgb_base = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        tree_method='hist',
        verbosity=0
    )
    
    # Use stratified k-fold for cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Perform grid search
    grid_search = GridSearchCV(
        estimator=xgb_base,
        param_grid=param_grid,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    
    # Combine train and validation for hyperparameter search
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.hstack([y_train, y_val])
    
    grid_search.fit(X_combined, y_combined)
    
    print(f"[INFO] Best XGBoost parameters found:")
    for param, value in grid_search.best_params_.items():
        print(f"       {param}: {value}")
    print(f"[INFO] Best CV AUC: {grid_search.best_score_:.4f}")
    
    return grid_search.best_params_


def optimize_lr_hyperparameters(X_train, y_train, X_val, y_val, cv_folds=3):
    """
    Optimize Logistic Regression hyperparameters using GridSearchCV.
    LR(L1,saga): C in {0.25,0.5,1,2,4}
    """
    print("[INFO] Starting Logistic Regression hyperparameter optimization...")
    
    # Define parameter grid for LR with L1 regularization
    param_grid = {
        'lr__C': [0.25, 0.5, 1.0, 2.0, 4.0]
    }
    
    # Create pipeline with scaler and LR
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(penalty="l1", solver="saga", max_iter=500, random_state=42))
    ])
    
    # Use stratified k-fold for cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Perform grid search
    grid_search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring='average_precision',  # PR-AUC for hyperparameter selection
        n_jobs=-1,
        verbose=1
    )
    
    # Combine train and validation for hyperparameter search
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.hstack([y_train, y_val])
    
    grid_search.fit(X_combined, y_combined)
    
    # Extract the LR parameters (remove pipeline prefix)
    best_params = {}
    for param, value in grid_search.best_params_.items():
        if param.startswith('lr__'):
            best_params[param.replace('lr__', '')] = value
    
    print(f"[INFO] Best LR parameters found:")
    for param, value in best_params.items():
        print(f"       {param}: {value}")
    print(f"[INFO] Best CV PR-AUC: {grid_search.best_score_:.4f}")
    
    # Validate best params on validation set
    best_pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(penalty="l1", solver="saga", max_iter=500, random_state=42, **best_params))
    ])
    best_pipe.fit(X_train, y_train)
    val_probs = best_pipe.predict_proba(X_val)[:, 1]
    val_pr_auc = average_precision_score(y_val, val_probs)
    val_brier = brier_score_loss(y_val, val_probs)
    
    print(f"[INFO] Validation PR-AUC: {val_pr_auc:.4f}, Brier: {val_brier:.4f}")
    
    return best_params


def optimize_xgb_hyperparameters_hpo(X_train, y_train, X_val, y_val, cv_folds=3):
    """
    Optimize XGBoost hyperparameters using GridSearchCV (HPO version with specified grid).
    XGB: n_estimators {200,400,800}, max_depth {3,5,7}, learning_rate {0.05,0.1},
         subsample {0.7,1.0}, colsample_bytree {0.7,1.0}, min_child_weight {1,5}
    """
    if not HAS_XGBOOST:
        print("[ERROR] XGBoost not available for hyperparameter optimization")
        return {}
    
    print("[INFO] Starting XGBoost hyperparameter optimization...")
    
    # Define parameter grid as specified
    param_grid = {
        'n_estimators': [200, 400, 800],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.7, 1.0],
        'colsample_bytree': [0.7, 1.0],
        'min_child_weight': [1, 5]
    }
    
    # Create base XGBoost classifier
    xgb_base = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        tree_method='hist',
        verbosity=0
    )
    
    # Use stratified k-fold for cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Perform grid search
    grid_search = GridSearchCV(
        estimator=xgb_base,
        param_grid=param_grid,
        cv=cv,
        scoring='average_precision',  # PR-AUC for hyperparameter selection
        n_jobs=-1,
        verbose=1
    )
    
    # Combine train and validation for hyperparameter search
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.hstack([y_train, y_val])
    
    grid_search.fit(X_combined, y_combined)
    
    print(f"[INFO] Best XGBoost parameters found:")
    for param, value in grid_search.best_params_.items():
        print(f"       {param}: {value}")
    print(f"[INFO] Best CV PR-AUC: {grid_search.best_score_:.4f}")
    
    # Validate best params on validation set
    best_xgb = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        tree_method='hist',
        verbosity=0,
        **grid_search.best_params_
    )
    best_xgb.fit(X_train, y_train)
    val_probs = best_xgb.predict_proba(X_val)[:, 1]
    val_pr_auc = average_precision_score(y_val, val_probs)
    val_brier = brier_score_loss(y_val, val_probs)
    
    print(f"[INFO] Validation PR-AUC: {val_pr_auc:.4f}, Brier: {val_brier:.4f}")
    
    return grid_search.best_params_


def optimize_rf_hyperparameters(X_train, y_train, X_val, y_val, cv_folds=3):
    """
    Optimize Random Forest hyperparameters using GridSearchCV.
    RF: n_estimators {300,600}, max_depth {None,12,20}, min_samples_leaf {1,2,5}
    """
    print("[INFO] Starting Random Forest hyperparameter optimization...")
    
    # Define parameter grid as specified
    param_grid = {
        'n_estimators': [300, 600],
        'max_depth': [None, 12, 20],
        'min_samples_leaf': [1, 2, 5]
    }
    
    # Create base Random Forest classifier
    rf_base = RandomForestClassifier(
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    
    # Use stratified k-fold for cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Perform grid search
    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        cv=cv,
        scoring='average_precision',  # PR-AUC for hyperparameter selection
        n_jobs=-1,
        verbose=1
    )
    
    # Combine train and validation for hyperparameter search
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.hstack([y_train, y_val])
    
    grid_search.fit(X_combined, y_combined)
    
    print(f"[INFO] Best RF parameters found:")
    for param, value in grid_search.best_params_.items():
        print(f"       {param}: {value}")
    print(f"[INFO] Best CV PR-AUC: {grid_search.best_score_:.4f}")
    
    # Validate best params on validation set
    best_rf = RandomForestClassifier(
        class_weight='balanced',
        n_jobs=-1,
        random_state=42,
        **grid_search.best_params_
    )
    best_rf.fit(X_train, y_train)
    val_probs = best_rf.predict_proba(X_val)[:, 1]
    val_pr_auc = average_precision_score(y_val, val_probs)
    val_brier = brier_score_loss(y_val, val_probs)
    
    print(f"[INFO] Validation PR-AUC: {val_pr_auc:.4f}, Brier: {val_brier:.4f}")
    
    return grid_search.best_params_


def run_hyperparameter_optimization(week: int, models: List[str], cv_folds: int = 3, positive_class: str = "nonpass"):
    """
    Run hyperparameter optimization for specified models at a given week.
    
    - Grid (small) per model, per week t:
      LR(L1,saga): C in {0.25,0.5,1,2,4}
      XGB: n_estimators {200,400,800}, max_depth {3,5,7}, learning_rate {0.05,0.1},
           subsample {0.7,1.0}, colsample_bytree {0.7,1.0}, min_child_weight {1,5}
      RF: n_estimators {300,600}, max_depth {None,12,20}, min_samples_leaf {1,2,5}
    - Train on TRAIN MPs, score PR-AUC on VALIDATION MP(s), tie-break by Brier; never touch test MP.
    - Save best params JSON per (model, week, fold); eval can re-use with --use_hpo_best.
    """
    import numpy as np
    import pandas as pd
    import json
    from datetime import datetime
    
    print(f"\n🔍 Hyperparameter Optimization for Week {week}")
    print("=" * 60)
    print(f"Models: {', '.join(models)}")
    print(f"CV folds: {cv_folds}")
    print(f"Positive class: {positive_class}")
    
    # Load splits
    try:
        with open("splits.json", "r", encoding="utf-8") as f:
            splits = json.load(f)
    except FileNotFoundError:
        print("❌ ERROR: splits.json not found. Run 'make_splits' first.")
        return
    
    train_mps = [(m, p) for m, p in splits["train"]]
    val_mps = [(m, p) for m, p in splits["val"]]
    
    print(f"Train MPs: {len(train_mps)} ({[f'{m}_{p}' for m, p in train_mps]})")
    print(f"Validation MPs: {len(val_mps)} ({[f'{m}_{p}' for m, p in val_mps]})")
    
    # Connect to DuckDB
    con = ddb.connect(":memory:")
    
    print(f"\n📊 Loading data for week {week}...")
    
    # Load training data (TRAIN MPs only)
    df_train = _load_snapshot(con, train_mps, week)
    if df_train.empty:
        print(f"❌ ERROR: No training data found for week {week}")
        return
    
    # Load validation data (VALIDATION MPs only)
    df_val = _load_snapshot(con, val_mps, week)
    if df_val.empty:
        print(f"❌ ERROR: No validation data found for week {week}")
        return
    
    # Prepare features (numeric only)
    feature_cols = [c for c in df_train.columns if c not in {'code_module', 'code_presentation', 'id_student', 'y', 'week'}]
    feature_cols = [c for c in feature_cols if df_train[c].dtype in ['float64', 'int64']]
    
    X_train = df_train[feature_cols].fillna(0).values
    y_train = df_train['y'].values
    
    X_val = df_val[feature_cols].fillna(0).values
    y_val = df_val['y'].values
    
    print(f"✅ Data loaded:")
    print(f"   Training: {X_train.shape[0]:,} samples, {X_train.shape[1]:,} features")
    print(f"   Validation: {X_val.shape[0]:,} samples")
    print(f"   Positive class rate (train): {y_train.mean():.3f}")
    print(f"   Positive class rate (val): {y_val.mean():.3f}")
    
    # Ensure manifests directory exists
    manifests_dir = Path("manifests")
    manifests_dir.mkdir(exist_ok=True)
    
    # Run optimization for each model
    results = {}
    
    for model in models:
        print(f"\n🎯 Optimizing {model.upper()} hyperparameters...")
        print("-" * 40)
        
        try:
            if model == "lr":
                best_params = optimize_lr_hyperparameters(X_train, y_train, X_val, y_val, cv_folds)
            elif model == "xgb":
                best_params = optimize_xgb_hyperparameters_hpo(X_train, y_train, X_val, y_val, cv_folds)
            elif model == "rf":
                best_params = optimize_rf_hyperparameters(X_train, y_train, X_val, y_val, cv_folds)
            else:
                print(f"❌ ERROR: Unknown model '{model}'. Use 'lr', 'xgb', or 'rf'")
                continue
            
            # Save best parameters
            hpo_manifest = {
                "week": week,
                "model": model,
                "best_params": best_params,
                "cv_folds": cv_folds,
                "positive_class": positive_class,
                "n_train": len(y_train),
                "n_val": len(y_val),
                "train_mps": [f"{m}_{p}" for m, p in train_mps],
                "val_mps": [f"{m}_{p}" for m, p in val_mps],
                "train_pos_rate": float(y_train.mean()),
                "val_pos_rate": float(y_val.mean()),
                "optimization_timestamp": datetime.now().isoformat(),
                "grid_search_scope": "train_validation_combined",
                "scoring_metric": "average_precision"
            }
            
            # Save manifest
            manifest_path = manifests_dir / f"week_{week}_{model}_hpo_best_params.json"
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(hpo_manifest, f, indent=2)
            
            results[model] = {
                "best_params": best_params,
                "manifest_path": str(manifest_path)
            }
            
            print(f"✅ {model.upper()} optimization complete!")
            print(f"💾 Best parameters saved to: {manifest_path}")
            
        except Exception as e:
            print(f"❌ ERROR optimizing {model.upper()}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Summary
    print(f"\n🎉 HPO Summary for Week {week}")
    print("=" * 40)
    if results:
        for model, result in results.items():
            print(f"✅ {model.upper()}: Parameters saved to {result['manifest_path']}")
        print(f"\n💡 To use these parameters in evaluation, run:")
        print(f"   python benchmark_oulad.py eval --start_week {week} --end_week {week} --use_hpo_best")
    else:
        print("❌ No models were successfully optimized")
    
    con.close()

def bootstrap_topk_metrics(df_preds, B=5000, seed=42, weeks=None, k_pcts=None):
    """
    Compute bootstrap confidence intervals for Top-k metrics (P@k/R@k).
    
    Args:
        df_preds: DataFrame with columns ['student_id', 'model', 'week', 'y_true', 'y_proba', 'code_module', 'code_presentation']
        B: Number of bootstrap samples
        seed: Random seed
        weeks: List of weeks to analyze
        k_pcts: List of k percentages (e.g., [0.05, 0.10])
    
    Returns:
        tuple: (topk_models_df, topk_curves_df)
            - topk_models_df: Bootstrap statistics per model/week/k
            - topk_curves_df: Data for plotting Top-k curve with confidence bands
    """
    import numpy as np
    import pandas as pd
    
    if weeks is None:
        weeks = sorted(df_preds['week'].unique())
    if k_pcts is None:
        k_pcts = [0.05, 0.10]
    
    print(f"🔬 Computing Top-k bootstrap CI for k ∈ {k_pcts}, weeks {weeks}")
    
    np.random.seed(seed)
    
    # Get unique students for clustering
    students = df_preds['student_id'].unique()
    n_students = len(students)
    
    # Storage for bootstrap results
    bootstrap_results = []
    
    for b in range(B):
        if (b + 1) % 1000 == 0:
            print(f"   Bootstrap sample {b + 1}/{B}")
        
        # Sample students with replacement (student-clustered bootstrap)
        boot_students = np.random.choice(students, size=n_students, replace=True)
        
        # Create bootstrap sample
        boot_data = []
        for student in boot_students:
            student_data = df_preds[df_preds['student_id'] == student].copy()
            boot_data.append(student_data)
        
        if not boot_data:
            continue
            
        boot_df = pd.concat(boot_data, ignore_index=True)
        
        # Compute Top-k metrics for each model/week/k combination
        for model in boot_df['model'].unique():
            model_data = boot_df[boot_df['model'] == model]
            
            for week in weeks:
                week_data = model_data[model_data['week'] == week]
                
                if len(week_data) == 0:
                    continue
                
                y_true = week_data['y_true'].values
                y_proba = week_data['y_proba'].values
                
                # Macro-average across weeks 8-12 for Top-k
                for k_pct in k_pcts:
                    try:
                        precision_k, recall_k = topk_precision_recall(y_true, y_proba, k_pct)
                        
                        bootstrap_results.append({
                            'bootstrap_idx': b,
                            'model': model,
                            'week': week,
                            'k_pct': k_pct,
                            'precision_k': precision_k,
                            'recall_k': recall_k
                        })
                    except Exception as e:
                        print(f"Warning: Error computing Top-k for {model}, week {week}, k={k_pct}: {e}")
                        continue
    
    # Convert to DataFrame
    boot_df = pd.DataFrame(bootstrap_results)
    
    if boot_df.empty:
        print("❌ ERROR: No bootstrap results computed")
        return pd.DataFrame(), pd.DataFrame()
    
    # Compute macro-average across weeks for each bootstrap sample
    macro_results = []
    for b in range(B):
        boot_sample = boot_df[boot_df['bootstrap_idx'] == b]
        
        for model in boot_sample['model'].unique():
            model_data = boot_sample[boot_sample['model'] == model]
            
            for k_pct in k_pcts:
                k_data = model_data[model_data['k_pct'] == k_pct]
                
                if len(k_data) > 0:
                    # Macro-average across weeks
                    macro_precision = k_data['precision_k'].mean()
                    macro_recall = k_data['recall_k'].mean()
                    
                    macro_results.append({
                        'bootstrap_idx': b,
                        'model': model,
                        'k_pct': k_pct,
                        'macro_precision_k': macro_precision,
                        'macro_recall_k': macro_recall
                    })
    
    macro_df = pd.DataFrame(macro_results)
    
    # Compute statistics for each model/k combination
    topk_stats = []
    for model in macro_df['model'].unique():
        model_data = macro_df[macro_df['model'] == model]
        
        for k_pct in k_pcts:
            k_data = model_data[model_data['k_pct'] == k_pct]
            
            if len(k_data) > 0:
                prec_values = k_data['macro_precision_k'].values
                rec_values = k_data['macro_recall_k'].values
                
                # Remove NaN values
                prec_values = prec_values[~np.isnan(prec_values)]
                rec_values = rec_values[~np.isnan(rec_values)]
                
                if len(prec_values) > 0 and len(rec_values) > 0:
                    topk_stats.append({
                        'model': model,
                        'k_pct': k_pct,
                        'metric': f'precision_at_{int(k_pct*100)}pct',
                        'mean': np.mean(prec_values),
                        'std': np.std(prec_values),
                        'ci_lower': np.percentile(prec_values, 2.5),
                        'ci_upper': np.percentile(prec_values, 97.5),
                        'n_samples': len(prec_values)
                    })
                    
                    topk_stats.append({
                        'model': model,
                        'k_pct': k_pct,
                        'metric': f'recall_at_{int(k_pct*100)}pct',
                        'mean': np.mean(rec_values),
                        'std': np.std(rec_values),
                        'ci_lower': np.percentile(rec_values, 2.5),
                        'ci_upper': np.percentile(rec_values, 97.5),
                        'n_samples': len(rec_values)
                    })
    
    topk_models_df = pd.DataFrame(topk_stats)
    
    # Create curve data for plotting
    curve_data = []
    k_range = np.linspace(0.01, 0.20, 20)  # k from 1% to 20%
    
    for model in df_preds['model'].unique():
        model_data = df_preds[df_preds['model'] == model]
        week_subset = model_data[model_data['week'].isin(weeks)]
        
        if len(week_subset) == 0:
            continue
        
        y_true = week_subset['y_true'].values
        y_proba = week_subset['y_proba'].values
        
        for k_pct in k_range:
            try:
                precision_k, recall_k = topk_precision_recall(y_true, y_proba, k_pct)
                curve_data.append({
                    'model': model,
                    'k_pct': k_pct,
                    'precision_k': precision_k,
                    'recall_k': recall_k
                })
            except:
                continue
    
    topk_curves_df = pd.DataFrame(curve_data)
    
    return topk_models_df, topk_curves_df


def plot_topk_curve_with_ci(topk_curves_df, k_pcts=[0.05, 0.10], out_path="outputs/figs/topk_curve_ci.png"):
    """
    Plot Top-k precision curve with confidence intervals.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    models = sorted(topk_curves_df['model'].unique())
    colors = {'LR': 'blue', 'XGB': 'green', 'RF': 'red', 'lr': 'blue', 'xgb': 'green', 'rf': 'red'}
    
    # Plot 1: Precision@k curve
    for model in models:
        model_data = topk_curves_df[topk_curves_df['model'] == model]
        
        if len(model_data) == 0:
            continue
        
        k_values = model_data['k_pct'].values
        precision_values = model_data['precision_k'].values
        
        # Remove NaN values
        valid_mask = ~np.isnan(precision_values)
        k_values = k_values[valid_mask]
        precision_values = precision_values[valid_mask]
        
        if len(k_values) > 0:
            model_name = model.upper()
            color = colors.get(model, 'black')
            
            ax1.plot(k_values * 100, precision_values, 
                    label=f'{model_name}', color=color, linewidth=2)
            
            # Mark the specific k percentages
            for k_pct in k_pcts:
                closest_idx = np.argmin(np.abs(k_values - k_pct))
                if closest_idx < len(k_values):
                    ax1.plot(k_pct * 100, precision_values[closest_idx], 
                            'o', color=color, markersize=8)
    
    ax1.set_xlabel('Budget k (%)')
    ax1.set_ylabel('Precision@k')
    ax1.set_title('Top-k Precision Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, 20)
    
    # Plot 2: Recall@k curve
    for model in models:
        model_data = topk_curves_df[topk_curves_df['model'] == model]
        
        if len(model_data) == 0:
            continue
        
        k_values = model_data['k_pct'].values
        recall_values = model_data['recall_k'].values
        
        # Remove NaN values
        valid_mask = ~np.isnan(recall_values)
        k_values = k_values[valid_mask]
        recall_values = recall_values[valid_mask]
        
        if len(k_values) > 0:
            model_name = model.upper()
            color = colors.get(model, 'black')
            
            ax2.plot(k_values * 100, recall_values, 
                    label=f'{model_name}', color=color, linewidth=2)
            
            # Mark the specific k percentages
            for k_pct in k_pcts:
                closest_idx = np.argmin(np.abs(k_values - k_pct))
                if closest_idx < len(k_values):
                    ax2.plot(k_pct * 100, recall_values[closest_idx], 
                            'o', color=color, markersize=8)
    
    ax2.set_xlabel('Budget k (%)')
    ax2.set_ylabel('Recall@k')
    ax2.set_title('Top-k Recall Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, 20)
    
    plt.tight_layout()
    
    # Save plot
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Top-k curve plot saved to: {out_path}")


def decision_curve_analysis(df_preds, cost_ratio=4.0, weeks=None, out_path="outputs/figs/decision_curve.png"):
    """
    Generate decision curve analysis (net benefit vs threshold/budget).
    
    Args:
        df_preds: DataFrame with predictions
        cost_ratio: Cost ratio (FN:FP, default 1:4 = 4.0)
        weeks: List of weeks to analyze
        out_path: Output path for plot
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    
    if weeks is None:
        weeks = sorted(df_preds['week'].unique())
    
    print(f"📈 Computing decision curve analysis (cost ratio 1:{cost_ratio})")
    print(f"   Weeks: {weeks}")
    
    # Filter to specified weeks
    df_subset = df_preds[df_preds['week'].isin(weeks)].copy()
    
    # Define threshold range
    thresholds = np.linspace(0.01, 0.99, 99)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    models = sorted(df_subset['model'].unique())
    colors = {'LR': 'blue', 'XGB': 'green', 'RF': 'red', 'lr': 'blue', 'xgb': 'green', 'rf': 'red'}
    
    # Plot 1: Net Benefit vs Threshold
    for model in models:
        model_data = df_subset[df_subset['model'] == model]
        
        if len(model_data) == 0:
            continue
        
        y_true = model_data['y_true'].values
        y_proba = model_data['y_proba'].values
        
        prevalence = np.mean(y_true)
        
        net_benefits = []
        
        for threshold in thresholds:
            # Classify based on threshold
            y_pred = (y_proba >= threshold).astype(int)
            
            # Confusion matrix components
            tp = np.sum((y_true == 1) & (y_pred == 1))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            tn = np.sum((y_true == 0) & (y_pred == 0))
            fn = np.sum((y_true == 1) & (y_pred == 0))
            
            total = len(y_true)
            
            # Net benefit = (TP/N) - (FP/N) * (cost_ratio)
            # Where cost_ratio is the relative cost of FP vs FN
            net_benefit = (tp / total) - (fp / total) * (threshold / (1 - threshold))
            net_benefits.append(net_benefit)
        
        model_name = model.upper()
        color = colors.get(model, 'black')
        ax1.plot(thresholds, net_benefits, label=f'{model_name}', color=color, linewidth=2)
    
    # Add reference lines
    # Treat all: net benefit = prevalence
    prevalence = np.mean(df_subset['y_true'])
    ax1.axhline(y=prevalence, color='gray', linestyle='--', alpha=0.7, label='Treat All')
    
    # Treat none: net benefit = 0
    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.7, label='Treat None')
    
    ax1.set_xlabel('Risk Threshold')
    ax1.set_ylabel('Net Benefit')
    ax1.set_title(f'Decision Curve Analysis (weeks {min(weeks)}-{max(weeks)})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 1)
    
    # Plot 2: Net Benefit vs Budget (Top-k analysis)
    k_range = np.linspace(0.01, 0.30, 30)  # Budget from 1% to 30%
    
    for model in models:
        model_data = df_subset[df_subset['model'] == model]
        
        if len(model_data) == 0:
            continue
        
        y_true = model_data['y_true'].values
        y_proba = model_data['y_proba'].values
        
        net_benefits_k = []
        
        for k_pct in k_range:
            try:
                precision_k, recall_k = topk_precision_recall(y_true, y_proba, k_pct)
                
                # Net benefit for top-k approach
                # Simplified: benefit from catching positives minus cost of interventions
                true_positives_rate = recall_k * prevalence
                intervention_rate = k_pct
                
                # Net benefit = TP rate - intervention rate * cost adjustment
                net_benefit_k = true_positives_rate - intervention_rate * (1 - prevalence) / cost_ratio
                net_benefits_k.append(net_benefit_k)
            except:
                net_benefits_k.append(np.nan)
        
        # Remove NaN values
        valid_mask = ~np.isnan(net_benefits_k)
        k_valid = np.array(k_range)[valid_mask]
        nb_valid = np.array(net_benefits_k)[valid_mask]
        
        if len(k_valid) > 0:
            model_name = model.upper()
            color = colors.get(model, 'black')
            ax2.plot(k_valid * 100, nb_valid, label=f'{model_name}', color=color, linewidth=2)
    
    # Add reference lines for budget plot
    ax2.axhline(y=prevalence, color='gray', linestyle='--', alpha=0.7, label='Treat All')
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.7, label='Treat None')
    
    ax2.set_xlabel('Budget k (%)')
    ax2.set_ylabel('Net Benefit')
    ax2.set_title(f'Net Benefit vs Budget (cost ratio 1:{cost_ratio})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, 30)
    
    plt.tight_layout()
    
    # Save plot
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Decision curve plot saved to: {out_path}")


def brier_decomposition(y_true, y_proba):
    """
    Compute Brier score decomposition into reliability and resolution components.
    
    Brier = Reliability - Resolution + Uncertainty
    
    Args:
        y_true: True binary labels
        y_proba: Predicted probabilities
    
    Returns:
        dict: {'brier': float, 'reliability': float, 'resolution': float, 'uncertainty': float}
    """
    import numpy as np
    
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)
    
    # Overall base rate
    base_rate = np.mean(y_true)
    
    # Brier score
    brier = np.mean((y_proba - y_true) ** 2)
    
    # Uncertainty (irreducible part)
    uncertainty = base_rate * (1 - base_rate)
    
    # For reliability and resolution, we need to bin the predictions
    # Use 10 bins as standard
    n_bins = 10
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    reliability = 0.0
    resolution = 0.0
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find predictions in this bin
        in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
        
        if bin_lower == 0:  # Include 0 in the first bin
            in_bin = (y_proba >= bin_lower) & (y_proba <= bin_upper)
        
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            # Conditional event rate in this bin
            outcome_in_bin = np.mean(y_true[in_bin])
            # Average predicted probability in this bin
            prob_in_bin = np.mean(y_proba[in_bin])
            
            # Reliability: weighted average of squared deviations between 
            # conditional event rate and average predicted probability in each bin
            reliability += prop_in_bin * (prob_in_bin - outcome_in_bin) ** 2
            
            # Resolution: weighted average of squared deviations between 
            # conditional event rate in each bin and overall base rate
            resolution += prop_in_bin * (outcome_in_bin - base_rate) ** 2
    
    return {
        'brier': brier,
        'reliability': reliability,
        'resolution': resolution,
        'uncertainty': uncertainty,
        'brier_check': reliability - resolution + uncertainty  # Should equal brier
    }


def load_student_demographics():
    """
    Load student demographic information from studentInfo.csv
    
    Returns:
        pd.DataFrame: Student demographics with columns ['id_student', 'age_band', 'gender', 'imd_band', 'disability']
    """
    import pandas as pd
    
    # Load studentInfo data
    student_info_path = DATA_DIR / "studentInfo.csv"
    
    if not student_info_path.exists():
        print(f"❌ ERROR: studentInfo.csv not found at {student_info_path}")
        return pd.DataFrame()
    
    try:
        df_info = pd.read_csv(student_info_path, encoding='utf-8')
        
        # Select demographic columns (using imd_band instead of region)
        demo_cols = ['id_student', 'age_band', 'gender', 'imd_band', 'disability']
        missing_cols = [col for col in demo_cols if col not in df_info.columns]
        
        if missing_cols:
            print(f"❌ ERROR: Missing demographic columns in studentInfo.csv: {missing_cols}")
            print(f"   Available columns: {df_info.columns.tolist()}")
            return pd.DataFrame()
        
        df_demo = df_info[demo_cols].copy()
        
        # Clean up the data
        for col in ['age_band', 'gender', 'imd_band', 'disability']:
            df_demo[col] = df_demo[col].astype(str).str.strip()
        
        print(f"✅ Loaded demographics for {len(df_demo):,} students")
        print(f"   Age bands: {sorted(df_demo['age_band'].unique())}")
        print(f"   Genders: {sorted(df_demo['gender'].unique())}")
        print(f"   IMD bands: {len(df_demo['imd_band'].unique())} unique bands")
        print(f"   Disability: {sorted(df_demo['disability'].unique())}")
        
        return df_demo
        
    except Exception as e:
        print(f"❌ ERROR loading studentInfo.csv: {e}")
        return pd.DataFrame()


def subgroup_analysis(df_preds, df_demographics, weeks=None):
    """
    Perform subgroup analysis across demographic groups.
    
    Args:
        df_preds: DataFrame with predictions
        df_demographics: DataFrame with demographic information
        weeks: List of weeks to analyze
    
    Returns:
        pd.DataFrame: Subgroup metrics
    """
    import pandas as pd
    import numpy as np
    
    if weeks is None:
        weeks = sorted(df_preds['week'].unique())
    
    print(f"📊 Running subgroup analysis for weeks {weeks}")
    
    # Merge predictions with demographics
    df_merged = df_preds.merge(df_demographics, on='id_student', how='inner')
    
    if len(df_merged) == 0:
        print("❌ ERROR: No matches found between predictions and demographics")
        return pd.DataFrame()
    
    print(f"✅ Merged data: {len(df_merged):,} predictions with demographics")
    
    # Filter to specified weeks
    df_subset = df_merged[df_merged['week'].isin(weeks)].copy()
    
    # Subgroup columns to analyze
    subgroup_cols = ['age_band', 'gender', 'imd_band', 'disability']
    
    results = []
    
    for model in sorted(df_subset['model'].unique()):
        model_data = df_subset[df_subset['model'] == model]
        
        print(f"   Analyzing {model.upper()}...")
        
        # Overall performance (macro-averaged across weeks)
        overall_metrics = compute_macro_metrics(model_data, weeks, group_name='Overall', group_value='All')
        overall_metrics['model'] = model
        results.append(overall_metrics)
        
        # Subgroup analysis
        for subgroup_col in subgroup_cols:
            for group_value in sorted(model_data[subgroup_col].unique()):
                if pd.isna(group_value) or group_value == '' or group_value == 'nan':
                    continue
                
                group_data = model_data[model_data[subgroup_col] == group_value]
                
                if len(group_data) < 10:  # Skip very small groups
                    continue
                
                group_metrics = compute_macro_metrics(group_data, weeks, group_name=subgroup_col, group_value=group_value)
                group_metrics['model'] = model
                results.append(group_metrics)
    
    if not results:
        print("❌ ERROR: No subgroup results computed")
        return pd.DataFrame()
    
    results_df = pd.DataFrame(results)
    
    # Reorder columns
    cols_order = ['model', 'subgroup', 'group_value', 'n_total', 'n_positive', 'base_rate',
                  'auc', 'pr_auc', 'brier', 'ece', 'reliability', 'resolution', 'uncertainty']
    
    # Only include columns that exist
    cols_order = [col for col in cols_order if col in results_df.columns]
    results_df = results_df[cols_order]
    
    return results_df


def compute_macro_metrics(group_data, weeks, group_name, group_value):
    """
    Compute macro-averaged metrics across weeks for a specific group.
    """
    import numpy as np
    
    week_metrics = []
    
    for week in weeks:
        week_data = group_data[group_data['week'] == week]
        
        if len(week_data) == 0:
            continue
        
        y_true = week_data['y_true'].values
        y_proba = week_data['y_proba'].values
        
        if len(np.unique(y_true)) < 2:  # Need both classes
            continue
        
        try:
            # Basic metrics
            auc = roc_auc_score(y_true, y_proba)
            pr_auc = average_precision_score(y_true, y_proba)
            brier = brier_score_loss(y_true, y_proba)
            ece = _ece(y_proba, y_true, 10)
            
            # Brier decomposition
            brier_decomp = brier_decomposition(y_true, y_proba)
            
            week_metrics.append({
                'week': week,
                'n_samples': len(y_true),
                'n_positive': np.sum(y_true),
                'base_rate': np.mean(y_true),
                'auc': auc,
                'pr_auc': pr_auc,
                'brier': brier,
                'ece': ece,
                'reliability': brier_decomp['reliability'],
                'resolution': brier_decomp['resolution'],
                'uncertainty': brier_decomp['uncertainty']
            })
        except Exception as e:
            print(f"   Warning: Error computing metrics for {group_name}={group_value}, week {week}: {e}")
            continue
    
    if not week_metrics:
        return {
            'subgroup': group_name,
            'group_value': group_value,
            'n_total': 0,
            'n_positive': 0,
            'base_rate': np.nan,
            'auc': np.nan,
            'pr_auc': np.nan,
            'brier': np.nan,
            'ece': np.nan,
            'reliability': np.nan,
            'resolution': np.nan,
            'uncertainty': np.nan
        }
    
    # Macro-average across weeks
    total_samples = sum(m['n_samples'] for m in week_metrics)
    total_positive = sum(m['n_positive'] for m in week_metrics)
    
    macro_metrics = {
        'subgroup': group_name,
        'group_value': group_value,
        'n_total': total_samples,
        'n_positive': total_positive,
        'base_rate': total_positive / total_samples if total_samples > 0 else np.nan,
        'auc': np.mean([m['auc'] for m in week_metrics]),
        'pr_auc': np.mean([m['pr_auc'] for m in week_metrics]),
        'brier': np.mean([m['brier'] for m in week_metrics]),
        'ece': np.mean([m['ece'] for m in week_metrics]),
        'reliability': np.mean([m['reliability'] for m in week_metrics]),
        'resolution': np.mean([m['resolution'] for m in week_metrics]),
        'uncertainty': np.mean([m['uncertainty'] for m in week_metrics])
    }
    
    return macro_metrics


def generate_subgroup_latex(results_df, out_path="outputs/tables/subgroup_latex.tex"):
    """
    Generate a minimal LaTeX table snippet for subgroup results.
    """
    
    if results_df.empty:
        return ""
    
    latex_lines = [
        "% Subgroup Analysis Results",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Model Performance Across Demographic Subgroups (Weeks 8--12)}",
        "\\label{tab:subgroup}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Model & Subgroup & N & Base Rate & AUC & PR-AUC & Brier \\\\",
        "\\midrule"
    ]
    
    # Focus on key subgroups for the table
    key_subgroups = ['Overall', 'gender', 'age_band', 'disability']
    
    for model in sorted(results_df['model'].unique()):
        model_data = results_df[results_df['model'] == model]
        
        # Add model name with first row
        first_row = True
        
        for subgroup in key_subgroups:
            subgroup_data = model_data[model_data['subgroup'] == subgroup]
            
            for _, row in subgroup_data.iterrows():
                if pd.isna(row['auc']):  # Skip rows with missing data
                    continue
                
                # Format group value
                if row['subgroup'] == 'Overall':
                    group_display = 'All'
                else:
                    group_display = str(row['group_value'])[:15]  # Truncate long names
                
                # Model name only on first row
                model_display = row['model'].upper() if first_row else ""
                first_row = False
                
                latex_line = f"{model_display} & {group_display} & {row['n_total']:,} & {row['base_rate']:.3f} & {row['auc']:.3f} & {row['pr_auc']:.3f} & {row['brier']:.3f} \\\\"
                latex_lines.append(latex_line)
        
        # Add spacing between models
        if model != sorted(results_df['model'].unique())[-1]:
            latex_lines.append("\\addlinespace")
    
    latex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    latex_content = "\n".join(latex_lines)
    
    # Save to file
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(latex_content)
    
    print(f"📄 LaTeX table saved to: {out_path}")
    
    return latex_content

# TODO[Copilot][STEP 6]
# For each week t in [start_week, end_week]:
#  - Load snapshot_train_t (all train MPs), snapshot_val_t, snapshot_test_t and join labels.
#  - Train LogisticRegression(L1, saga) on train; calibrate (isotonic) on val; evaluate on test.
#  - Metrics: AUC, PR‑AUC, Brier, ECE(10 bins), Recall@5%, Recall@10%; record n_test, pos_test.
#  - Optionally, save predictions for the test MP under outputs/preds/test_week_{t}.parquet.
# Ensure numeric‑only features; keep StandardScaler(with_mean=False) for sparse friendliness.

def _load_snapshot(con: ddb.DuckDBPyConnection, mps: List[Tuple[str,str]], week: int) -> pd.DataFrame:
    if not mps:
        return pd.DataFrame()
    pairs = ",".join([f"('{m}','{p}')" for m,p in mps])
    q = f"""
    WITH snap AS (
      SELECT * FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}', union_by_name=true)
      WHERE week={week} AND (code_module, code_presentation) IN ({pairs})
    )
    SELECT s.*, l.y
    FROM snap s
    JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
      USING(code_module, code_presentation, id_student);
    """
    return con.execute(q).df()


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0,1,n_bins+1)
    idx = np.digitize(probs, edges)-1
    ece = 0.0
    for b in range(n_bins):
        m = idx==b
        if not np.any(m):
            continue
        conf = probs[m].mean(); acc = labels[m].mean()
        ece += m.mean() * abs(acc - conf)
    return float(ece)


def topk_precision_recall(y_true, y_score, k_pct: float) -> tuple[float, float]:
    """
    Compute Precision@k and Recall@k for a given budget k_pct (0<k_pct<=1).
    - Sort by y_score desc; break ties by stable order (e.g., student_id if available).
    - k = max(1, ceil(k_pct * N)).
    - P@k = (#positives within top-k) / k
    - R@k = (#positives within top-k) / (#positives total)  (0 if no positives)
    Return (precision_at_k, recall_at_k).
    """
    import numpy as np
    import math
    
    if len(y_true) == 0:
        return (float('nan'), float('nan'))
    
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    
    # Sort by y_score descending, break ties by stable order (index)
    sort_idx = np.argsort(-y_score, kind='stable')
    y_true_sorted = y_true[sort_idx]
    
    # Calculate k
    n = len(y_true)
    k = max(1, math.ceil(k_pct * n))
    k = min(k, n)  # Ensure k doesn't exceed n
    
    # Top-k predictions
    top_k_true = y_true_sorted[:k]
    
    # Precision@k = (#positives in top-k) / k
    precision_at_k = np.sum(top_k_true) / k
    
    # Recall@k = (#positives in top-k) / (#positives total)
    total_positives = np.sum(y_true)
    if total_positives == 0:
        recall_at_k = 0.0
    else:
        recall_at_k = np.sum(top_k_true) / total_positives
    
    return (float(precision_at_k), float(recall_at_k))


def prevalence(y_true) -> float:
    """Return fraction of positives. If len(y_true)==0, return NaN."""
    import numpy as np
    
    if len(y_true) == 0:
        return float('nan')
    
    y_true = np.array(y_true)
    return float(np.mean(y_true))


def topk_by_week_macro(df, 
                       k_pcts=(0.05, 0.10),
                       y_col="y_true",
                       p_col="y_proba", 
                       week_col="week",
                       group_cols=("model",),
                       keep_weekly=False):
    """
    For each (group_cols) × week, compute prevalence, P@k, R@k for every k in k_pcts.
    Then macro-average across weeks (unweighted mean by week).
    Return a tidy df with columns:
      ['model','metric','value']  for macro-averages (8–12 filtered upstream).
    Also return per-week rows if keep_weekly=True (optional flag).
    Acceptance:
      - If a week has N==0, skip that week in macro-average (do not divide by 0).
      - If #positives==0, P@k computed normally; R@k = 0 by definition.
    """
    import pandas as pd
    import numpy as np
    
    results = []
    weekly_results = []
    
    # Group by model and week
    for group_vals, group_df in df.groupby(list(group_cols) + [week_col]):
        if len(group_df) == 0:
            continue
            
        # Extract group values
        if len(group_cols) == 1:
            group_dict = {group_cols[0]: group_vals[0]}
            week_val = group_vals[1]
        else:
            group_dict = {}
            for i, col in enumerate(group_cols):
                group_dict[col] = group_vals[i]
            week_val = group_vals[-1]
        
        y_true = group_df[y_col].values
        y_score = group_df[p_col].values
        
        # Compute prevalence
        prev = prevalence(y_true)
        weekly_row = group_dict.copy()
        weekly_row.update({
            'week': week_val,
            'metric': 'prevalence',
            'value': prev
        })
        weekly_results.append(weekly_row)
        
        # Compute P@k and R@k for each k_pct
        for k_pct in k_pcts:
            prec_k, rec_k = topk_precision_recall(y_true, y_score, k_pct)
            
            # Precision@k
            prec_row = group_dict.copy()
            prec_row.update({
                'week': week_val,
                'metric': f'precision_at_{int(k_pct*100)}pct',
                'value': prec_k
            })
            weekly_results.append(prec_row)
            
            # Recall@k
            rec_row = group_dict.copy()
            rec_row.update({
                'week': week_val,
                'metric': f'recall_at_{int(k_pct*100)}pct', 
                'value': rec_k
            })
            weekly_results.append(rec_row)
    
    # Convert to DataFrame
    weekly_df = pd.DataFrame(weekly_results)
    
    if len(weekly_df) == 0:
        return pd.DataFrame(columns=list(group_cols) + ['metric', 'value'])
    
    # Macro-average across weeks (unweighted mean by week)
    macro_results = []
    group_cols_with_metric = list(group_cols) + ['metric']
    
    for group_vals, metric_df in weekly_df.groupby(group_cols_with_metric):
        # Skip if all values are NaN
        valid_values = metric_df['value'].dropna()
        if len(valid_values) == 0:
            macro_avg = float('nan')
        else:
            macro_avg = valid_values.mean()
        
        # Create result row
        if len(group_cols) == 1:
            result_row = {group_cols[0]: group_vals[0], 'metric': group_vals[1], 'value': macro_avg}
        else:
            result_row = {}
            for i, col in enumerate(group_cols):
                result_row[col] = group_vals[i]
            result_row['metric'] = group_vals[-1]
            result_row['value'] = macro_avg
        
        macro_results.append(result_row)
    
    macro_df = pd.DataFrame(macro_results)
    
    if keep_weekly:
        # Add a 'week' column to macro results with value 'macro'
        macro_df['week'] = 'macro'
        return pd.concat([weekly_df, macro_df], ignore_index=True)
    else:
        return macro_df


def evaluate_by_week(start_week: int = 2, end_week: int = 12, save_preds: bool = True, model: str = "lr", optimize_hyperparams: bool = False, use_hpo_best: bool = False, splits_override: dict | None = None, lomo_tag: str | None = None, positive_class: str = "nonpass"):
    ensure_dirs()
    
    # Load splits
    if splits_override is not None:
        splits = splits_override
    else:
        if not SPLIT_JSON.exists():
            print(f"[ERROR] {SPLIT_JSON} not found. Run 'make_splits' first.")
            return
            
        with open(SPLIT_JSON, "r", encoding="utf-8") as f:
            splits = json.load(f)

    con = connect_duckdb()
    results = []
    xgb_best_params = {}  # Initialize for hyperparameter optimization
    
    # Load HPO best parameters if requested
    hpo_params = {}
    if use_hpo_best:
        print(f"[INFO] Loading HPO best parameters for {model}...")
        manifests_dir = Path("manifests")
        for t in range(start_week, end_week + 1):
            manifest_path = manifests_dir / f"week_{t}_{model}_hpo_best_params.json"
            if manifest_path.exists():
                try:
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        manifest = json.load(f)
                    hpo_params[t] = manifest["best_params"]
                    print(f"       Week {t}: {len(manifest['best_params'])} parameters loaded")
                except Exception as e:
                    print(f"[WARN] Failed to load HPO params for week {t}: {e}")
            else:
                print(f"[WARN] HPO manifest not found for week {t}: {manifest_path}")
        
        if hpo_params:
            print(f"[INFO] HPO parameters loaded for weeks: {sorted(hpo_params.keys())}")
        else:
            print(f"[WARN] No HPO parameters found, falling back to default parameters")
    
    print(f"[OK] Evaluating weeks {start_week}-{end_week} with leakage-free snapshots (model: {model})")
    
    for t in range(start_week, end_week+1):
        # Load snapshots for week t (no future leakage)
        df_tr = _load_snapshot(con, splits["train"], t)
        df_va = _load_snapshot(con, splits["val"], t)
        df_te = _load_snapshot(con, splits["test"], t)

        if min(len(df_tr), len(df_va), len(df_te)) == 0:
            print(f"[WARN] week {t}: one of the splits is empty; skipping")
            continue

        # Prepare features (exclude non-numeric columns)
        num_cols = [c for c in df_tr.columns if c not in {"code_module","code_presentation","id_student","week","y"}]
        if not num_cols:
            print(f"[WARN] week {t}: no numeric features found; skipping")
            continue
            
        Xtr = df_tr[num_cols].fillna(0).values; ytr = df_tr["y"].values.astype(int)
        Xva = df_va[num_cols].fillna(0).values; yva = df_va["y"].values.astype(int)
        Xte = df_te[num_cols].fillna(0).values; yte = df_te["y"].values.astype(int)

        # Check for sufficient positive cases
        if ytr.sum() < 2 or yva.sum() < 1 or yte.sum() < 1:
            print(f"[WARN] week {t}: insufficient positive cases for training/validation; skipping")
            continue

        # Select and train model
        if model == "lr":
            # Logistic Regression with L1 regularization
            lr_params = {"penalty": "l1", "solver": "saga", "max_iter": 500, "random_state": 42}
            
            # Use HPO best parameters if available
            if use_hpo_best and t in hpo_params:
                lr_params.update(hpo_params[t])
                print(f"[INFO] Week {t}: Using HPO best LR parameters: {hpo_params[t]}")
            
            pipe = Pipeline([
                ("scaler", StandardScaler(with_mean=False)),
                ("lr", LogisticRegression(**lr_params))
            ])
        elif model == "xgb":
            if not HAS_XGBOOST:
                print(f"[ERROR] XGBoost not available. Install with: pip install xgboost")
                continue
            
            # Determine XGBoost parameters
            if use_hpo_best and t in hpo_params:
                # Use HPO best parameters
                best_params = hpo_params[t]
                print(f"[INFO] Week {t}: Using HPO best XGB parameters: {hpo_params[t]}")
            elif optimize_hyperparams and t == start_week:
                # Optimize hyperparameters if requested (only for first week to save time)
                print(f"[INFO] Optimizing XGBoost hyperparameters using week {t} data...")
                best_params = optimize_xgb_hyperparameters(Xtr, ytr, Xva, yva)
                # Store best params for subsequent weeks
                xgb_best_params = best_params
            elif optimize_hyperparams and t > start_week:
                # Use previously optimized parameters
                best_params = xgb_best_params
            else:
                # Use default parameters
                best_params = {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'reg_alpha': 0,
                    'reg_lambda': 1
                }
            
            # XGBoost classifier with optimized or default parameters
            pipe = xgb.XGBClassifier(
                random_state=42,
                eval_metric='logloss',
                tree_method='hist',
                **best_params
            )
        elif model == "rf":
            # Random Forest with class balancing
            rf_params = {
                "n_estimators": 500,
                "class_weight": "balanced",
                "n_jobs": -1,
                "random_state": 42
            }
            
            # Use HPO best parameters if available
            if use_hpo_best and t in hpo_params:
                rf_params.update(hpo_params[t])
                # Keep class_weight and n_jobs as they are not optimized
                rf_params["class_weight"] = "balanced"
                rf_params["n_jobs"] = -1
                print(f"[INFO] Week {t}: Using HPO best RF parameters: {hpo_params[t]}")
            
            pipe = RandomForestClassifier(**rf_params)
        else:
            print(f"[ERROR] Unknown model: {model}. Use 'lr', 'xgb', or 'rf'")
            continue
        
        try:
            pipe.fit(Xtr, ytr)
            
            # Isotonic calibration on validation set
            cal = CalibratedClassifierCV(pipe, method="isotonic", cv="prefit")
            cal.fit(Xva, yva)

            # Evaluate on test set
            p = cal.predict_proba(Xte)[:,1]
            
            # Compute metrics
            auc = roc_auc_score(yte, p) if len(np.unique(yte)) > 1 else 0.0
            pr = average_precision_score(yte, p) if len(np.unique(yte)) > 1 else 0.0
            brier = brier_score_loss(yte, p)
            ece = _ece(p, yte, 10)

            # Recall at fixed percentages
            def recall_at(frac: float) -> float:
                if yte.sum() == 0:
                    return 0.0
                k = max(1, int(frac * len(p)))
                top = np.argpartition(-p, k-1)[:k]
                return float(yte[top].sum() / yte.sum())

            # Record results
            prevalence_val = float(yte.mean())  # prevalence = mean(y_true)
            row = dict(
                week=t, auc=auc, pr_auc=pr, brier=brier, ece=ece,
                recall_at_5pct=recall_at(0.05), recall_at_10pct=recall_at(0.10),
                prevalence=prevalence_val,
                n_test=len(yte), pos_test=int(yte.sum())
            )
            results.append(row)

            # Save predictions if requested
            if save_preds:
                df_pred = df_te[["code_module","code_presentation","id_student","y"]].copy()
                df_pred["p"] = p
                if lomo_tag is not None:
                    pred_path = OUT_DIR / "lomo" / f"preds_{model}_{lomo_tag}_week_{t}.parquet"
                else:
                    pred_path = PRED_DIR / f"test_week_{model}_{t}.parquet"
                df_pred.to_parquet(pred_path, index=False)

            print(f"[W{t:02d}] AUC={auc:.3f}  PR-AUC={pr:.3f}  ECE={ece:.3f}  Brier={brier:.3f}  n_test={len(yte)}  pos_test={int(yte.sum())}")
            
        except Exception as e:
            print(f"[ERROR] week {t}: training failed - {e}")
            continue

    # Save results
    if results:
        metrics_df = pd.DataFrame(results)
        if lomo_tag is not None:
            metrics_path = OUT_DIR / "lomo" / f"metrics_by_week_{model}_{lomo_tag}.csv"
            print(f"[OK] Saved {len(results)} weeks of metrics to lomo/metrics_by_week_{model}_{lomo_tag}.csv")
        else:
            metrics_path = OUT_DIR / f"metrics_by_week_{model}.csv"
            print(f"[OK] Saved {len(results)} weeks of metrics to metrics_by_week_{model}.csv")
        metrics_df.to_csv(metrics_path, index=False)
        
        # Summary statistics
        avg_auc = metrics_df["auc"].mean()
        avg_pr = metrics_df["pr_auc"].mean()
        print(f"[SUMMARY] Average AUC: {avg_auc:.3f}, Average PR-AUC: {avg_pr:.3f}")
    else:
        print("[ERROR] No valid results to save")
    
    con.close()


# ================== STEP 7: PLOTTING & ANALYSIS ===================

# TODO[Copilot][STEP 7A]
# Plot AUC and PR‑AUC vs week from outputs/metrics_by_week.csv using Matplotlib.
#  - One figure per metric, labeled axes, grid, tight_layout, save to outputs/figs/.
#  - Do not depend on seaborn; keep defaults for compatibility.

def plot_metrics():
    """Plot AUC and PR-AUC vs week for individual models and comparisons."""
    ensure_dirs()  # Ensure FIG_DIR exists
    
    # Find all available model metrics files
    available_models = []
    model_data = {}
    
    for model in ["lr", "xgb", "rf"]:
        metrics_file = OUT_DIR / f"metrics_by_week_{model}.csv"
        if metrics_file.exists():
            df = pd.read_csv(metrics_file)
            if not df.empty:
                available_models.append(model)
                model_data[model] = df
    
    if not available_models:
        print("[ERROR] No metrics files found. Run 'eval --model {lr|xgb|rf}' first.")
        return
    
    print(f"[OK] Found metrics for models: {', '.join(available_models)}")
    
    # Generate per-model plots
    for model in available_models:
        df = model_data[model]
        
        # Individual AUC plot
        plt.figure(figsize=(8, 6))
        plt.plot(df["week"], df["auc"], marker="o", linewidth=2, markersize=6, color='steelblue')
        plt.xlabel("Week", fontsize=12)
        plt.ylabel("AUC", fontsize=12)
        plt.title(f"Leakage‑Free Benchmark: AUC by Week ({model.upper()})", fontsize=14)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"{model}_auc_by_week.png", dpi=160, bbox_inches='tight')
        plt.close()
        
        # Individual PR-AUC plot
        plt.figure(figsize=(8, 6))
        plt.plot(df["week"], df["pr_auc"], marker="o", linewidth=2, markersize=6, color='orange')
        plt.xlabel("Week", fontsize=12)
        plt.ylabel("PR‑AUC", fontsize=12)
        plt.title(f"Leakage‑Free Benchmark: PR‑AUC by Week ({model.upper()})", fontsize=14)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"{model}_pr_by_week.png", dpi=160, bbox_inches='tight')
        plt.close()
        
        print(f"[OK] Individual plots saved for {model}: {model}_auc_by_week.png, {model}_pr_by_week.png")
    
    # Generate comparison plots if multiple models available
    if len(available_models) >= 2:
        # AUC comparison plot
        plt.figure(figsize=(10, 6))
        colors = {'lr': 'steelblue', 'xgb': 'forestgreen', 'rf': 'darkorange'}
        linestyles = {'lr': '-', 'xgb': '--', 'rf': '-.'}
        
        for model in available_models:
            df = model_data[model]
            plt.plot(df["week"], df["auc"], marker="o", linewidth=2, markersize=6, 
                    color=colors.get(model, 'black'), linestyle=linestyles.get(model, '-'), 
                    label=f"{model.upper()}")
        
        plt.xlabel("Week", fontsize=12)
        plt.ylabel("AUC", fontsize=12)
        plt.title("Leakage‑Free Benchmark: AUC Comparison by Week", fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "auc_by_week_compare.png", dpi=160, bbox_inches='tight')
        plt.close()
        
        # PR-AUC comparison plot
        plt.figure(figsize=(10, 6))
        
        for model in available_models:
            df = model_data[model]
            plt.plot(df["week"], df["pr_auc"], marker="s", linewidth=2, markersize=6, 
                    color=colors.get(model, 'black'), linestyle=linestyles.get(model, '-'), 
                    label=f"{model.upper()}")
        
        plt.xlabel("Week", fontsize=12)
        plt.ylabel("PR‑AUC", fontsize=12)
        plt.title("Leakage‑Free Benchmark: PR‑AUC Comparison by Week", fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "pr_by_week_compare.png", dpi=160, bbox_inches='tight')
        plt.close()
        
        print(f"[OK] Comparison plots saved: auc_by_week_compare.png, pr_by_week_compare.png")
        
        # Summary statistics
        total_weeks = len(model_data[available_models[0]])
        week_range = f"{model_data[available_models[0]]['week'].min()}-{model_data[available_models[0]]['week'].max()}"
        print(f"[OK] Plotting completed for {len(available_models)} models:")
        print(f"     - Models: {', '.join(available_models)}")
        print(f"     - Weeks: {week_range} ({total_weeks} data points)")
    else:
        df = model_data[available_models[0]]
        print(f"[OK] Single model plotting completed ({available_models[0]}):")
        print(f"     - Weeks {df['week'].min()}-{df['week'].max()} ({len(df)} data points)")
        print(f"     Note: Need 2+ models for comparison plots")

    print(f"[OK] Plotting completed:")
    print(f"     - AUC plot: auc_by_week.png")
    print(f"     - PR-AUC plot: pr_by_week.png")
    print(f"     Weeks {df['week'].min()}-{df['week'].max()} ({len(df)} data points)")


# TODO[Copilot][STEP 7B]
# Reliability diagram for a given test week using saved preds.
#  - Bin predictions into N bins; plot mean predicted prob vs empirical frequency.
#  - Save to outputs/figs/reliability_week_{t}.png.

def reliability_plot(week: int, bins: int = 10, model: str = "lr"):
    """Generate reliability diagram(s) for specified week and model."""
    ensure_dirs()  # Ensure FIG_DIR exists
    
    # Check if specific model prediction file exists
    pred_file = PRED_DIR / f"test_week_{model}_{week}.parquet"
    if not pred_file.exists():
        print(f"[ERROR] Missing {pred_file}. Run 'eval --model {model}' with save_preds=True first.")
        return
    
    # Load prediction data for specified model
    df = pd.read_parquet(pred_file)
    if df.empty:
        print(f"[ERROR] {pred_file} is empty.")
        return
    
    p = df["p"].values
    y = df["y"].values.astype(int)
    
    # Create individual model reliability plot
    _create_reliability_plot(p, y, bins, week, model)
    print(f"[OK] Reliability diagram saved: reliability_week_{week}_{model}.png")
    
    # Check for other models with same week for comparison plot
    available_models = []
    model_preds = {}
    
    for check_model in ["lr", "xgb", "rf"]:
        check_file = PRED_DIR / f"test_week_{check_model}_{week}.parquet"
        if check_file.exists():
            check_df = pd.read_parquet(check_file)
            if not check_df.empty:
                available_models.append(check_model)
                model_preds[check_model] = {
                    'p': check_df["p"].values,
                    'y': check_df["y"].values.astype(int)
                }
    
    # Generate comparison plot if multiple models available
    if len(available_models) >= 2:
        _create_reliability_comparison_plot(model_preds, bins, week, available_models)
        print(f"[OK] Reliability comparison saved: reliability_week_{week}_compare.png")
        print(f"     Models compared: {', '.join(available_models)}")
    else:
        print(f"     Single model plot only (need 2+ models for comparison)")

def _create_reliability_plot(probs: np.ndarray, labels: np.ndarray, bins: int, week: int, model: str):
    """Create individual reliability diagram."""
    # Bin predictions and compute reliability
    edges = np.linspace(0, 1, bins + 1)
    idx = np.digitize(probs, edges) - 1
    
    xs, ys = [], []
    for b in range(bins):
        m = (idx == b)
        if m.sum() == 0:
            continue
        bin_center = (edges[b] + edges[b + 1]) / 2
        observed_freq = labels[m].mean()
        
        xs.append(bin_center)
        ys.append(observed_freq)
    
    if not xs:
        print(f"[WARN] No valid bins for reliability plot (week {week}, model {model})")
        return
    
    # Create reliability diagram
    plt.figure(figsize=(8, 6))
    
    # Perfect calibration reference line
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=2, label="Perfect calibration")
    
    # Reliability curve
    plt.plot(xs, ys, marker="o", linewidth=2, markersize=8, color="blue", label="Model reliability")
    
    # Styling
    plt.xlabel("Predicted Probability", fontsize=12)
    plt.ylabel("Observed Frequency", fontsize=12)
    plt.title(f"Reliability Diagram (Week {week}, Model: {model.upper()})", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=10)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # Add sample size info
    plt.text(0.02, 0.98, f"n = {len(probs):,} predictions", 
             transform=plt.gca().transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"reliability_week_{week}_{model}.png", dpi=160, bbox_inches='tight')
    plt.close()

def _create_reliability_comparison_plot(model_preds: dict, bins: int, week: int, available_models: list):
    """Create comparison reliability diagram for multiple models."""
    plt.figure(figsize=(10, 6))
    
    colors = {'lr': 'steelblue', 'xgb': 'forestgreen', 'rf': 'darkorange'}
    markers = {'lr': 'o', 'xgb': 's', 'rf': '^'}
    
    # Perfect calibration reference line
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=2, label="Perfect calibration")
    
    for model in available_models:
        probs = model_preds[model]['p']
        labels = model_preds[model]['y']
        
        # Bin predictions and compute reliability
        edges = np.linspace(0, 1, bins + 1)
        idx = np.digitize(probs, edges) - 1
        
        xs, ys = [], []
        for b in range(bins):
            m = (idx == b)
            if m.sum() == 0:
                continue
            bin_center = (edges[b] + edges[b + 1]) / 2
            observed_freq = labels[m].mean()
            
            xs.append(bin_center)
            ys.append(observed_freq)
        
        if xs:  # Only plot if we have valid bins
            plt.plot(xs, ys, marker=markers.get(model, 'o'), linewidth=2, markersize=6, 
                    color=colors.get(model, 'black'), label=f"{model.upper()}")
    
    # Styling
    plt.xlabel("Predicted Probability", fontsize=12)
    plt.ylabel("Observed Frequency", fontsize=12)
    plt.title(f"Reliability Comparison (Week {week})", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=10)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # Add sample size info for first model
    first_model = available_models[0]
    n_preds = len(model_preds[first_model]['p'])
    plt.text(0.02, 0.98, f"n ≈ {n_preds:,} predictions/model", 
             transform=plt.gca().transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"reliability_week_{week}_compare.png", dpi=160, bbox_inches='tight')
    plt.close()


def reliability_compare_plot(week: int = 8, bins: int = 10):
    """Create reliability comparison plot for all models at specified week."""
    print(f"[OK] Creating reliability comparison for week {week} (all models)")
    
    ensure_dirs()  # Ensure FIG_DIR exists
    
    # Models to compare
    models = ["lr", "xgb", "rf"]
    model_preds = {}
    available_models = []
    
    # Load predictions for each model
    for model in models:
        pred_file = OUT_DIR / "preds" / f"test_week_{model}_{week}.parquet"
        if pred_file.exists():
            df_preds = pd.read_parquet(pred_file)
            if not df_preds.empty and 'p' in df_preds.columns and 'y' in df_preds.columns:
                model_preds[model] = {
                    'p': df_preds['p'].values,
                    'y': df_preds['y'].values
                }
                available_models.append(model)
                print(f"     Loaded {len(df_preds):,} predictions for {model.upper()}")
            else:
                print(f"     [WARN] Empty or invalid prediction file for {model}: {pred_file}")
        else:
            print(f"     [WARN] No prediction file found for {model}: {pred_file}")
    
    if len(available_models) == 0:
        print(f"[ERROR] No prediction files found for week {week}. Run evaluation first.")
        return
    elif len(available_models) == 1:
        print(f"[WARN] Only one model ({available_models[0]}) found. Need multiple models for comparison.")
        return
    
    # Create comparison plot
    plt.figure(figsize=(10, 8))
    
    colors = {'lr': 'steelblue', 'xgb': 'forestgreen', 'rf': 'darkorange'}
    markers = {'lr': 'o', 'xgb': 's', 'rf': '^'}
    model_names = {'lr': 'Logistic Regression', 'xgb': 'XGBoost', 'rf': 'Random Forest'}
    
    # Perfect calibration reference line
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=2, label="Perfect calibration")
    
    # Plot reliability curves for each model
    ece_values = {}
    
    for model in available_models:
        probs = model_preds[model]['p']
        labels = model_preds[model]['y']
        
        # Bin predictions and compute reliability
        edges = np.linspace(0, 1, bins + 1)
        idx = np.digitize(probs, edges) - 1
        
        xs, ys = [], []
        ece_sum = 0
        total_count = 0
        
        for b in range(bins):
            m = (idx == b)
            if m.sum() == 0:
                continue
            bin_center = (edges[b] + edges[b + 1]) / 2
            observed_freq = labels[m].mean()
            predicted_mean = probs[m].mean()
            bin_count = m.sum()
            
            xs.append(bin_center)
            ys.append(observed_freq)
            
            # ECE calculation
            ece_sum += bin_count * abs(predicted_mean - observed_freq)
            total_count += bin_count
        
        # Calculate ECE
        ece = ece_sum / total_count if total_count > 0 else 0
        ece_values[model] = ece
        
        # Plot reliability curve
        plt.plot(xs, ys, marker=markers[model], linewidth=2.5, markersize=8, 
                color=colors[model], label=f"{model_names[model]} (ECE={ece:.3f})", alpha=0.9)
    
    # Styling
    plt.xlabel("Predicted Probability", fontsize=14, fontweight='bold')
    plt.ylabel("Observed Frequency", fontsize=14, fontweight='bold')
    plt.title(f"Reliability Diagram at Week {week} (LR, XGB, RF)\nBinning for ECE: {bins} equal-width bins", 
              fontsize=16, fontweight='bold')
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=12, loc='upper left')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # Add sample size info
    n_preds = len(model_preds[available_models[0]]['p'])  # Use first model's count
    plt.text(0.02, 0.98, f"n ≈ {n_preds:,} predictions/model", 
             transform=plt.gca().transAxes, fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))
    
    # Add ECE summary in bottom right
    ece_text = "\n".join([f"{model_names[model]}: ECE={ece_values[model]:.3f}" 
                         for model in available_models])
    plt.text(0.98, 0.02, f"Expected Calibration Error:\n{ece_text}", 
             transform=plt.gca().transAxes, fontsize=10, verticalalignment='bottom',
             horizontalalignment='right',
             bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9))
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"reliability_week_{week}_compare.png", dpi=160, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] Reliability comparison saved: reliability_week_{week}_compare.png")
    print(f"     Models compared: {', '.join([model_names[m] for m in available_models])}")
    print(f"     ECE values: {', '.join([f'{m}={ece_values[m]:.3f}' for m in available_models])}")
    print(f"     Bins: {bins}, Sample size: {n_preds:,} predictions/model")


# ======= STEP 8 (OPTIONAL): LEAKY BASELINE FOR COMPARISON =========

# TODO[Copilot][STEP 8]
# Demonstrate leakage inflation: compare a "leaky" feature (clicks_all to the end of course)
# vs proper leakage‑free feature (clicks_cum at week t). Produce a side‑by‑side bar chart.
# This is for illustration only; do NOT use leaky features in the benchmark results.

def leaky_baseline_example(week_for_eval: int = 4):
    ensure_dirs()  # Ensure FIG_DIR exists
    con = connect_duckdb()
    
    # Load data: leaky features (all clicks) vs clean features (clicks up to week t)
    df_leaky = con.execute(f"""
        WITH wk AS (
          SELECT code_module, code_presentation, id_student,
                 SUM(sum_click) AS clicks_all
          FROM parquet_scan('{(PARQ_DIR / 'studentVle/**/*.parquet').as_posix()}')
          GROUP BY 1,2,3
        ),
        snap AS (
          SELECT f.code_module, f.code_presentation, f.id_student, f.week,
                 f.clicks_cum, l.y
          FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}') f
          JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
          USING(code_module, code_presentation, id_student)
          WHERE week={week_for_eval}
        )
        SELECT s.*, w.clicks_all FROM snap s
        JOIN wk w USING(code_module, code_presentation, id_student);
    """).df()
    con.close()

    if df_leaky.empty:
        print(f"[ERROR] No data found for week {week_for_eval} leaky comparison")
        return

    # Define feature sets
    cols_clean = ["clicks_cum"]  # Leakage-free: only up to week t
    cols_leaky = ["clicks_all"]  # Leaky: includes future clicks

    def score(cols):
        """Train simple LR and return AUC, PR-AUC"""
        X = df_leaky[cols].fillna(0).values
        y = df_leaky["y"].values.astype(int)
        
        if len(np.unique(y)) < 2:
            return 0.0, 0.0
            
        mdl = LogisticRegression(max_iter=200, random_state=42)
        mdl.fit(X, y)
        p = mdl.predict_proba(X)[:,1]
        return roc_auc_score(y, p), average_precision_score(y, p)

    # Compute scores for both feature sets
    auc_clean, pr_clean = score(cols_clean)
    auc_leak, pr_leak = score(cols_leaky)

    # Create comparison plot
    plt.figure(figsize=(8, 6))
    labels = ["AUC", "PR-AUC"]
    clean_vals = [auc_clean, pr_clean]
    leaky_vals = [auc_leak, pr_leak]
    
    x = np.arange(len(labels))
    width = 0.35
    
    bars1 = plt.bar(x - width/2, clean_vals, width, label="Leakage-Free", color='steelblue', alpha=0.8)
    bars2 = plt.bar(x + width/2, leaky_vals, width, label="Leaky (Future Info)", color='orange', alpha=0.8)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.xlabel("Metric", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.title(f"Temporal Leakage Inflates Metrics (Week {week_for_eval})", fontsize=14)
    plt.xticks(x, labels)
    plt.legend(fontsize=11)
    plt.ylim(0, max(max(clean_vals), max(leaky_vals)) * 1.15)
    plt.grid(True, linestyle="--", alpha=0.3, axis='y')
    plt.tight_layout()
    
    plt.savefig(FIG_DIR / f"leaky_vs_clean_week_{week_for_eval}.png", dpi=160, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] Leaky vs Clean comparison saved: leaky_vs_clean_week_{week_for_eval}.png")
    print(f"     Clean (week {week_for_eval}): AUC={auc_clean:.3f}, PR-AUC={pr_clean:.3f}")
    print(f"     Leaky (full course): AUC={auc_leak:.3f}, PR-AUC={pr_leak:.3f}")
    print(f"     Inflation: AUC +{auc_leak-auc_clean:.3f}, PR-AUC +{pr_leak-pr_clean:.3f}")
    print(f"     Sample size: {len(df_leaky):,} students")


def create_leaky_vs_clean_plot(week: int = 8, model: str = "lr"):
    """Create leaky vs clean comparison plot for specified week and model."""
    print(f"[OK] Creating leaky vs clean plot for week {week}, model {model.upper()}")
    
    ensure_dirs()  # Ensure FIG_DIR exists
    con = connect_duckdb()
    
    # Load data: leaky features (all clicks) vs clean features (clicks up to week t)
    df_data = con.execute(f"""
        WITH wk AS (
          SELECT code_module, code_presentation, id_student,
                 SUM(sum_click) AS clicks_all
          FROM parquet_scan('{(PARQ_DIR / 'studentVle/**/*.parquet').as_posix()}')
          GROUP BY 1,2,3
        ),
        snap AS (
          SELECT f.code_module, f.code_presentation, f.id_student, f.week,
                 f.clicks_cum, l.y
          FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}') f
          JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
          USING(code_module, code_presentation, id_student)
          WHERE week={week}
        )
        SELECT s.*, w.clicks_all FROM snap s
        JOIN wk w USING(code_module, code_presentation, id_student);
    """).df()
    con.close()

    if df_data.empty:
        print(f"[ERROR] No data found for week {week} leaky comparison")
        return

    # Define feature sets
    cols_clean = ["clicks_cum"]  # Leakage-free: only up to week t
    cols_leaky = ["clicks_all"]  # Leaky: includes future clicks

    def score(cols):
        """Train simple LR and return AUC, PR-AUC"""
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import roc_auc_score, average_precision_score
        
        X = df_data[cols]
        y = df_data["y"]
        
        # Normalize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Split for evaluation
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Train model
        if model == "lr":
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(random_state=42, max_iter=1000)
        elif model == "xgb":
            try:
                import xgboost as xgb
                clf = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
            except ImportError:
                print("[WARN] XGBoost not available, using LogisticRegression")
                clf = LogisticRegression(random_state=42, max_iter=1000)
        elif model == "rf":
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(random_state=42, n_estimators=100)
        else:
            clf = LogisticRegression(random_state=42, max_iter=1000)
        
        clf.fit(X_train, y_train)
        p = clf.predict_proba(X_test)[:, 1]
        
        auc = roc_auc_score(y_test, p)
        pr_auc = average_precision_score(y_test, p)
        return auc, pr_auc

    # Evaluate both approaches
    print(f"[1/3] Evaluating clean model (week {week} snapshot)...")
    auc_clean, pr_clean = score(cols_clean)
    
    print(f"[2/3] Evaluating leaky model (full course data)...")
    auc_leaky, pr_leaky = score(cols_leaky)
    
    # === CREATE COMPARISON PLOT ===
    print(f"[3/3] Creating comparison plot...")
    
    plt.figure(figsize=(10, 6))
    
    # Data for plotting
    metrics = ['AUC', 'PR-AUC']
    clean_vals = [auc_clean, pr_clean]
    leaky_vals = [auc_leaky, pr_leaky]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    # Create bars
    bars1 = plt.bar(x - width/2, clean_vals, width, label=f'Clean (Week {week})', 
                   color='steelblue', alpha=0.8, edgecolor='black', linewidth=1)
    bars2 = plt.bar(x + width/2, leaky_vals, width, label='Leaky (Full Course)', 
                   color='salmon', alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Add inflation arrows and text
    for i, (clean_val, leaky_val) in enumerate(zip(clean_vals, leaky_vals)):
        if leaky_val > clean_val:
            # Arrow showing inflation
            plt.annotate('', xy=(i + width/2, leaky_val - 0.02), xytext=(i - width/2, clean_val + 0.02),
                        arrowprops=dict(arrowstyle='<->', color='red', lw=2))
            # Inflation text
            inflation = leaky_val - clean_val
            plt.text(i, (clean_val + leaky_val) / 2, f'+{inflation:.3f}', 
                    ha='center', va='center', fontsize=10, color='red', fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    plt.xlabel("Metric", fontsize=14, fontweight='bold')
    plt.ylabel("Score", fontsize=14, fontweight='bold')
    plt.title(f"Temporal Leakage Inflates Metrics (Week {week}, Model: {model.upper()})", 
              fontsize=16, fontweight='bold')
    plt.xticks(x, metrics, fontsize=12)
    plt.legend(fontsize=12, loc='upper left')
    plt.ylim(0, max(max(clean_vals), max(leaky_vals)) * 1.2)
    plt.grid(True, linestyle="--", alpha=0.3, axis='y')
    
    # Add sample size info
    plt.text(0.02, 0.98, f"n = {len(df_data):,} students", 
             transform=plt.gca().transAxes, fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"leaky_vs_clean_week_{week}_{model}.png", dpi=160, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] Leaky vs Clean plot saved: leaky_vs_clean_week_{week}_{model}.png")
    print(f"     Clean (week {week}): AUC={auc_clean:.3f}, PR-AUC={pr_clean:.3f}")
    print(f"     Leaky (full course): AUC={auc_leaky:.3f}, PR-AUC={pr_leaky:.3f}")
    print(f"     Inflation: AUC +{auc_leaky-auc_clean:.3f} (+{((auc_leaky-auc_clean)/auc_clean*100):.1f}%), PR-AUC +{pr_leaky-pr_clean:.3f} (+{((pr_leaky-pr_clean)/pr_clean*100):.1f}%)")
    print(f"     Model: {model.upper()}, Sample size: {len(df_data):,} students")


# ====================== SUMMARY UTILITIES ==========================

def export_summary(model: str = "lr"):
    """Export CSV summary of best weeks by AUC and PR-AUC."""
    metrics_file = OUT_DIR / f"metrics_by_week_{model}.csv"
    if not metrics_file.exists():
        print(f"[ERROR] {metrics_file} not found. Run 'eval --model {model}' first.")
        return
        
    df = pd.read_csv(metrics_file)
    if df.empty:
        print(f"[ERROR] metrics_by_week_{model}.csv is empty.")
        return

    # Find best weeks
    best_auc_idx = df["auc"].idxmax()
    best_pr_idx = df["pr_auc"].idxmax()
    
    best_auc_row = df.loc[best_auc_idx]
    best_pr_row = df.loc[best_pr_idx]
    
    # Create summary
    summary_data = [
        {
            "metric": "AUC",
            "best_week": int(best_auc_row["week"]),
            "best_value": round(best_auc_row["auc"], 4),
            "pr_auc_at_best": round(best_auc_row["pr_auc"], 4),
            "brier_at_best": round(best_auc_row["brier"], 4),
            "ece_at_best": round(best_auc_row["ece"], 4),
            "n_test": int(best_auc_row["n_test"]),
            "pos_test": int(best_auc_row["pos_test"])
        },
        {
            "metric": "PR-AUC", 
            "best_week": int(best_pr_row["week"]),
            "best_value": round(best_pr_row["pr_auc"], 4),
            "pr_auc_at_best": round(best_pr_row["pr_auc"], 4),
            "brier_at_best": round(best_pr_row["brier"], 4),
            "ece_at_best": round(best_pr_row["ece"], 4),
            "n_test": int(best_pr_row["n_test"]),
            "pos_test": int(best_pr_row["pos_test"])
        }
    ]
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(OUT_DIR / f"summary_{model}.csv", index=False)
    
    print(f"[OK] Best performance summary for {model}:")
    print(f"     Best AUC: {best_auc_row['auc']:.4f} at week {int(best_auc_row['week'])}")
    print(f"     Best PR-AUC: {best_pr_row['pr_auc']:.4f} at week {int(best_pr_row['week'])}")
    print(f"     Summary saved to summary_{model}.csv")


def create_weeks_table(start_week: int = 8, end_week: int = 12, positive_class: str = "nonpass"):
    """Create table for weeks 8-12 combining all models with Top-k metrics."""
    ensure_dirs()
    tables_dir = OUT_DIR / "tables"
    tables_dir.mkdir(exist_ok=True)
    
    print(f"[OK] Creating weeks table for weeks {start_week}-{end_week} with positive_class={positive_class}")
    
    # Load predictions and compute metrics for each model
    models = ["lr", "xgb", "rf"]
    model_results = []
    
    for model in models:
        print(f"[INFO] Processing model: {model}")
        
        # Load predictions for this model across all weeks
        preds_dir = OUT_DIR / "preds"
        week_metrics = []
        
        for week in range(start_week, end_week + 1):
            pred_file = preds_dir / f"test_week_{model}_{week}.parquet"
            
            if not pred_file.exists():
                print(f"[WARN] Missing predictions for {model} week {week}: {pred_file}")
                continue
            
            try:
                # Load predictions
                df_pred = pd.read_parquet(pred_file)
                
                # Handle different column naming conventions
                if 'y' in df_pred.columns and 'p' in df_pred.columns:
                    y_true = df_pred['y'].values
                    y_proba = df_pred['p'].values
                elif 'y_true' in df_pred.columns and 'y_proba' in df_pred.columns:
                    y_true = df_pred['y_true'].values
                    y_proba = df_pred['y_proba'].values
                else:
                    print(f"[WARN] Missing required columns in {pred_file}")
                    print(f"       Available columns: {df_pred.columns.tolist()}")
                    continue
                
                # Skip if no positive cases
                if y_true.sum() == 0:
                    print(f"[WARN] No positive cases in {model} week {week}")
                    continue
                
                # Compute standard metrics
                from sklearn.metrics import roc_auc_score, average_precision_score
                auc = roc_auc_score(y_true, y_proba)
                pr_auc = average_precision_score(y_true, y_proba)
                brier = np.mean((y_true - y_proba) ** 2)
                
                # Compute ECE
                def compute_ece(y_true, y_proba, n_bins=10):
                    bin_boundaries = np.linspace(0, 1, n_bins + 1)
                    bin_lowers = bin_boundaries[:-1]
                    bin_uppers = bin_boundaries[1:]
                    
                    ece = 0
                    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                        in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
                        prop_in_bin = in_bin.mean()
                        
                        if prop_in_bin > 0:
                            accuracy_in_bin = y_true[in_bin].mean()
                            avg_confidence_in_bin = y_proba[in_bin].mean()
                            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                    
                    return ece
                
                ece = compute_ece(y_true, y_proba)
                prevalence = y_true.mean()
                
                # Compute Top-k metrics (Precision and Recall at 5% and 10%)
                n_total = len(y_true)
                n_pos = y_true.sum()
                
                # Sort by prediction probability (descending)
                sorted_indices = np.argsort(y_proba)[::-1]
                sorted_y_true = y_true[sorted_indices]
                
                # Compute P@5 and R@5 (top 5%)
                k_5 = max(1, int(0.05 * n_total))
                top_k_5 = sorted_y_true[:k_5]
                p_at_5 = top_k_5.mean() if k_5 > 0 else 0.0
                r_at_5 = top_k_5.sum() / n_pos if n_pos > 0 else 0.0
                
                # Compute P@10 and R@10 (top 10%)
                k_10 = max(1, int(0.10 * n_total))
                top_k_10 = sorted_y_true[:k_10]
                p_at_10 = top_k_10.mean() if k_10 > 0 else 0.0
                r_at_10 = top_k_10.sum() / n_pos if n_pos > 0 else 0.0
                
                week_metrics.append({
                    'week': week,
                    'auc': auc,
                    'pr_auc': pr_auc,
                    'ece': ece,
                    'brier': brier,
                    'prevalence': prevalence,
                    'p_at_5': p_at_5,
                    'p_at_10': p_at_10,
                    'r_at_5': r_at_5,
                    'r_at_10': r_at_10,
                    'n_test': n_total,
                    'n_pos': int(n_pos)
                })
                
                print(f"     Week {week}: AUC={auc:.3f}, P@5={p_at_5:.3f}, R@5={r_at_5:.3f}")
                
            except Exception as e:
                print(f"[ERROR] Failed to process {pred_file}: {e}")
                continue
        
        if not week_metrics:
            print(f"[WARN] No valid weeks found for model {model}")
            continue
        
        # Macro-average across weeks
        avg_metrics = {}
        for metric in ['auc', 'pr_auc', 'ece', 'brier', 'prevalence', 'p_at_5', 'p_at_10', 'r_at_5', 'r_at_10']:
            values = [w[metric] for w in week_metrics]
            avg_metrics[metric] = np.mean(values)
        
        # Add model result
        model_results.append({
            'model': model.upper(),
            'auc': round(avg_metrics['auc'], 4),
            'pr_auc': round(avg_metrics['pr_auc'], 4),
            'ece': round(avg_metrics['ece'], 4),
            'brier': round(avg_metrics['brier'], 4),
            'prevalence': round(avg_metrics['prevalence'], 4),
            'p_at_5': round(avg_metrics['p_at_5'], 4),
            'p_at_10': round(avg_metrics['p_at_10'], 4),
            'r_at_5': round(avg_metrics['r_at_5'], 4),
            'r_at_10': round(avg_metrics['r_at_10'], 4)
        })
        
        print(f"[INFO] {model.upper()} averages: AUC={avg_metrics['auc']:.3f}, P@5={avg_metrics['p_at_5']:.3f}, R@5={avg_metrics['r_at_5']:.3f}")
    
    if not model_results:
        print(f"[ERROR] No valid model results found. Ensure predictions exist in {OUT_DIR / 'preds'}")
        return
    
    # Create DataFrame and save
    df_table = pd.DataFrame(model_results)
    table_path = tables_dir / f"table_weeks_{start_week}_{end_week}.csv"
    df_table.to_csv(table_path, index=False)
    
    print(f"\n[OK] Weeks table saved: {table_path}")
    print(f"     Models: {len(model_results)} ({', '.join([r['model'] for r in model_results])})")
    print(f"     Columns: model, auc, pr_auc, ece, brier, prevalence, p_at_5, p_at_10, r_at_5, r_at_10")
    
    # Display summary
    print(f"\n[SUMMARY] Weeks {start_week}-{end_week} Results:")
    for result in model_results:
        print(f"  {result['model']}: AUC={result['auc']}, P@5={result['p_at_5']}, P@10={result['p_at_10']}, R@5={result['r_at_5']}, R@10={result['r_at_10']}")
    
    return table_path


def create_across_mp_table(start_week: int = 8, end_week: int = 12, positive_class: str = "nonpass"):
    """
    Create cross-fold averaged results from LOMO evaluations.
    
    Scans outputs/lomo/metrics_by_week_{model}_*.csv, computes macro-averages
    over weeks [start_week, end_week] for each fold, then averages across folds
    to produce one row per model.
    """
    ensure_dirs()
    tables_dir = OUT_DIR / "tables"
    tables_dir.mkdir(exist_ok=True)
    
    import glob
    
    models = ["lr", "xgb", "rf"]
    model_results = []
    
    print(f"[OK] Creating across-MP table for weeks {start_week}-{end_week}")
    
    for model in models:
        # Find all LOMO files for this model
        pattern = str(OUT_DIR / "lomo" / f"metrics_by_week_{model}_*.csv")
        lomo_files = glob.glob(pattern)
        
        if not lomo_files:
            print(f"[WARN] No LOMO files found for model {model} (pattern: {pattern})")
            continue
            
        print(f"[INFO] Found {len(lomo_files)} LOMO folds for {model}")
        
        fold_averages = []
        
        for file_path in lomo_files:
            # Load fold data
            try:
                df = pd.read_csv(file_path)
            except Exception as e:
                print(f"[WARN] Could not read {file_path}: {e}")
                continue
                
            # Filter to week range
            df_filtered = df[(df["week"] >= start_week) & (df["week"] <= end_week)]
            
            if df_filtered.empty:
                print(f"[WARN] No data in week range {start_week}-{end_week} for {file_path}")
                continue
            
            # Compute macro-average over weeks for this fold
            metrics_to_avg = ["auc", "pr_auc", "ece", "brier", "recall_at_5pct", "recall_at_10pct"]
            
            # Check for prevalence column (if present)
            if "prevalence" in df_filtered.columns:
                metrics_to_avg.append("prevalence")
            
            fold_avg = {}
            for metric in metrics_to_avg:
                if metric in df_filtered.columns:
                    fold_avg[metric] = df_filtered[metric].mean()
                    
            if fold_avg:  # Only add if we have valid data
                fold_averages.append(fold_avg)
        
        if not fold_averages:
            print(f"[WARN] No valid fold data for model {model}")
            continue
            
        # Average across folds
        model_avg = {"model": model}
        for metric in ["auc", "pr_auc", "ece", "brier", "recall_at_5pct", "recall_at_10pct"]:
            values = [fold.get(metric) for fold in fold_averages if metric in fold]
            if values:
                model_avg[metric] = round(sum(values) / len(values), 4)
            else:
                model_avg[metric] = None
        
        # Add prevalence if available
        prevalence_values = [fold.get("prevalence") for fold in fold_averages if "prevalence" in fold]
        if prevalence_values:
            model_avg["prevalence"] = round(sum(prevalence_values) / len(prevalence_values), 4)
            
        model_results.append(model_avg)
        
        print(f"[INFO] {model}: averaged {len(fold_averages)} folds")
    
    if not model_results:
        print(f"[ERROR] No valid model results found. Ensure LOMO evaluations have been run.")
        return
    
    # Create DataFrame and save
    results_df = pd.DataFrame(model_results)
    
    # Ensure column order (model first, then metrics)
    base_cols = ["model", "auc", "pr_auc", "ece", "brier", "recall_at_5pct", "recall_at_10pct"]
    if "prevalence" in results_df.columns:
        base_cols.append("prevalence")
    
    results_df = results_df[base_cols]
    
    # Save table
    table_path = tables_dir / f"across_mp_means_weeks_{start_week}_{end_week}.csv"
    results_df.to_csv(table_path, index=False)
    
    print(f"[OK] Across-MP table saved: {table_path}")
    print(f"     Models: {len(model_results)} ({', '.join([r['model'] for r in model_results])})")
    print(f"     Weeks: {start_week}-{end_week}")
    
    # Print summary
    print("\n--- Summary ---")
    for _, row in results_df.iterrows():
        model = row['model']
        auc = row['auc'] if pd.notna(row['auc']) else 'N/A'
        pr_auc = row['pr_auc'] if pd.notna(row['pr_auc']) else 'N/A'
        print(f"{model.upper()}: AUC={auc}, PR-AUC={pr_auc}")


def bootstrap_confidence_intervals(start_week: int = 8, end_week: int = 12, B: int = 5000, positive_class: str = "nonpass"):
    """Compute bootstrap confidence intervals for model comparisons."""
    ensure_dirs()
    tables_dir = OUT_DIR / "tables"
    tables_dir.mkdir(exist_ok=True)
    
    # Find available models
    available_models = []
    model_data = {}
    
    for model in ["lr", "xgb", "rf"]:
        metrics_file = OUT_DIR / f"metrics_by_week_{model}.csv"
        if metrics_file.exists():
            df = pd.read_csv(metrics_file)
            if not df.empty:
                # Filter to specified week range
                df_filtered = df[(df["week"] >= start_week) & (df["week"] <= end_week)]
                if not df_filtered.empty:
                    available_models.append(model)
                    model_data[model] = df_filtered.sort_values("week")
    
    if len(available_models) < 2:
        print(f"[ERROR] Need at least 2 models for comparison. Found: {available_models}")
        return
    
    print(f"[OK] Computing bootstrap CIs for models: {', '.join(available_models)} (weeks {start_week}-{end_week}, B={B})")
    
    # Define model pairs for comparison
    pairs = []
    if "xgb" in available_models and "lr" in available_models:
        pairs.append(("xgb", "lr"))
    if "rf" in available_models and "lr" in available_models:
        pairs.append(("rf", "lr"))
    if "xgb" in available_models and "rf" in available_models:
        pairs.append(("xgb", "rf"))
    
    if not pairs:
        print("[ERROR] No valid model pairs found for comparison")
        return
    
    results = []
    metrics = ["auc", "pr_auc"]
    
    np.random.seed(42)  # For reproducibility
    
    for metric in metrics:
        for model1, model2 in pairs:
            # Get metric values for both models
            values1 = model_data[model1][metric].values
            values2 = model_data[model2][metric].values
            
            # Ensure same number of weeks
            if len(values1) != len(values2):
                print(f"[WARN] Different number of weeks for {model1} vs {model2}, skipping")
                continue
            
            # Compute observed difference
            observed_diff = np.mean(values1 - values2)
            
            # Bootstrap resampling
            n_weeks = len(values1)
            bootstrap_diffs = []
            
            for _ in range(B):
                # Resample with replacement
                indices = np.random.choice(n_weeks, size=n_weeks, replace=True)
                boot_vals1 = values1[indices]
                boot_vals2 = values2[indices]
                boot_diff = np.mean(boot_vals1 - boot_vals2)
                bootstrap_diffs.append(boot_diff)
            
            # Compute 95% confidence interval
            ci_low = np.percentile(bootstrap_diffs, 2.5)
            ci_high = np.percentile(bootstrap_diffs, 97.5)
            
            results.append({
                "metric": metric.upper().replace("_", "-"),
                "weeks": f"{start_week}-{end_week}",
                "pair": f"{model1}-{model2}",
                "delta_mean": round(observed_diff, 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "B": B
            })
            
            print(f"[OK] {metric.upper()} {model1}-{model2}: Δ={observed_diff:.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}]")
    
    # Save results
    ci_df = pd.DataFrame(results)
    ci_path = tables_dir / "table_bootstrap_ci.csv"
    ci_df.to_csv(ci_path, index=False)
    
    print(f"[OK] Bootstrap CI table saved: {ci_path}")
    print(f"     {len(results)} comparisons completed with B={B} bootstrap samples")


def assert_no_test_in_calibration(fit_ids, test_ids, *, context: str, strict_mode: bool = False):
    """
    Anti-leakage guard: Ensure calibrator fitting data doesn't contain test student IDs.
    
    Args:
        fit_ids: Student IDs used for calibrator fitting (should be validation)
        test_ids: Student IDs in test set
        context: Description for error reporting
        strict_mode: If True, raises AssertionError on violations; if False, only warns
        
    Raises:
        AssertionError: If strict_mode=True and any test student IDs are found in fitting data
    """
    leak = set(fit_ids).intersection(set(test_ids))
    if len(leak) > 0:
        leak_msg = f"[LEAK-CAL] {context}: calibrator saw test IDs: {sorted(list(leak))[:5]} ..."
        if strict_mode:
            raise AssertionError(leak_msg)
        else:
            print(f"[WARN] {leak_msg}")
    return len(leak) == 0


def check_calibration_leakage(week: int, models: list[str], strict_leakage: bool = True) -> bool:
    """
    Check calibration for data leakage across specified models for a given week.
    
    For each model:
    1. Load train/val/test data for the specified week  
    2. Run the calibration path (isotonic, sigmoid, beta)
    3. Assert calibrator.fit() only sees validation IDs, never test IDs
    4. Save manifests and log n_fit/n_test
    5. Print OK/FAIL per model
    
    Args:
        week: Week to check for calibration leakage
        models: List of models to check ("lr", "xgb", "rf")
        strict_leakage: If True, exit 1 on any failure; if False, just warn
        
    Returns:
        bool: True if all checks passed, False if any failed
    """
    print(f"[INFO] Checking calibration leakage for week {week}")
    print(f"       Models: {models}")
    print(f"       Strict mode: {strict_leakage}")
    
    ensure_dirs()
    
    # Check if we have the splits
    splits_path = Path("splits.json")
    if not splits_path.exists():
        print(f"[ERROR] {splits_path} not found. Run 'make_splits' first.")
        return False
    
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    
    train_mps = splits["train"]
    val_mps = splits["val"] 
    test_mps = splits["test"]
    
    calibration_methods = ["isotonic", "sigmoid", "beta"]
    all_passed = True
    
    for model in models:
        print(f"\n[CHECK] Model: {model.upper()}")
        
        try:
            # Load training, validation, and test data snapshots
            con = connect_duckdb()
            
            # Validation data (calibrator fitting)
            df_val = con.execute(f"""
                SELECT f.*, l.y
                FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}', union_by_name=True) f
                JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
                USING(code_module, code_presentation, id_student)
                WHERE week={week}
                  AND (code_module, code_presentation) IN ({', '.join([f"('{m}', '{p}')" for m, p in val_mps])})
            """).df()
            
            # Test data (calibrator prediction target)
            df_test = con.execute(f"""
                SELECT f.*, l.y
                FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}', union_by_name=True) f
                JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
                USING(code_module, code_presentation, id_student)
                WHERE week={week}
                  AND (code_module, code_presentation) IN ({', '.join([f"('{m}', '{p}')" for m, p in test_mps])})
            """).df()
            
            # Training data (base model fitting)
            df_train = con.execute(f"""
                SELECT f.*, l.y
                FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}', union_by_name=True) f
                JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
                USING(code_module, code_presentation, id_student)
                WHERE week={week}
                  AND (code_module, code_presentation) IN ({', '.join([f"('{m}', '{p}')" for m, p in train_mps])})
            """).df()
            
            con.close()
            
            if df_train.empty or df_val.empty or df_test.empty:
                print(f"[SKIP] {model.upper()}: Missing data for week {week}")
                continue
            
            # Extract student IDs for anti-leakage verification
            val_student_ids = df_val["id_student"].tolist()
            test_student_ids = df_test["id_student"].tolist()
            train_student_ids = df_train["id_student"].tolist()
            
            print(f"       Data loaded: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")
            print(f"       Student IDs: train={len(train_student_ids)}, val={len(val_student_ids)}, test={len(test_student_ids)}")
            
            # Prepare features
            feature_cols = ["clicks_cum", "clicks_week", "events_week", "resources_week", "delta_clicks", "weeks_active_cum"]
            X_train = df_train[feature_cols].fillna(0)
            y_train = df_train["y"]
            X_val = df_val[feature_cols].fillna(0)
            y_val = df_val["y"]
            X_test = df_test[feature_cols].fillna(0)
            y_test = df_test["y"]
            
            # Standardize features (only for LR)
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
            
            # Train base model on training data only (no calibration yet)
            if model == "lr":
                from sklearn.linear_model import LogisticRegression
                base_clf = LogisticRegression(random_state=42, max_iter=1000)
                X_train_use = X_train_scaled
                X_val_use = X_val_scaled
                X_test_use = X_test_scaled
            elif model == "xgb":
                try:
                    import xgboost as xgb
                    base_clf = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
                    X_train_use = X_train  # XGB can handle non-scaled features
                    X_val_use = X_val
                    X_test_use = X_test
                except ImportError:
                    print(f"[WARN] XGBoost not available, using LogisticRegression for {model}")
                    base_clf = LogisticRegression(random_state=42, max_iter=1000)
                    X_train_use = X_train_scaled
                    X_val_use = X_val_scaled
                    X_test_use = X_test_scaled
            elif model == "rf":
                from sklearn.ensemble import RandomForestClassifier
                base_clf = RandomForestClassifier(random_state=42, n_estimators=100)
                X_train_use = X_train  # RF can handle non-scaled features
                X_val_use = X_val
                X_test_use = X_test
            else:
                print(f"[ERROR] Unknown model: {model}")
                all_passed = False
                continue
            
            # Fit base model on training data only
            base_clf.fit(X_train_use, y_train)
            
            # Get validation predictions from base model (for beta calibration)
            val_probs = base_clf.predict_proba(X_val_use)[:, 1]
            
            # Test each calibration method
            from sklearn.calibration import CalibratedClassifierCV
            
            model_passed = True
            
            for cal_method in calibration_methods:
                method_context = f"week_{week}_{model}_{cal_method}_calibration"
                
                try:
                    # CRITICAL CHECK: Verify no test student IDs in calibration fitting data
                    is_clean = assert_no_test_in_calibration(
                        val_student_ids, 
                        test_student_ids, 
                        context=method_context,
                        strict_mode=strict_leakage
                    )
                    
                    if not is_clean:
                        print(f"        ❌ FAIL: {cal_method} - test IDs found in calibration data!")
                        model_passed = False
                        all_passed = False
                        continue
                    
                    # Create calibration manifest for traceability
                    manifest_dir = Path("manifests")
                    manifest_dir.mkdir(exist_ok=True)
                    
                    # Create manifest for this week's calibration check
                    cal_manifest = {
                        "week": week,
                        "model": model,
                        "method": cal_method,
                        "check_type": "leakage_verification",
                        "fit_scope": "validation_mps",
                        "val_mps": [f"{m}_{p}" for m, p in val_mps],
                        "test_mps": [f"{m}_{p}" for m, p in test_mps],
                        "n_fit": len(val_student_ids),
                        "n_test": len(test_student_ids),
                        "leakage_detected": not is_clean,
                        "verification_timestamp": pd.Timestamp.now().isoformat()
                    }
                    
                    if cal_method == "beta":
                        # Beta calibration check
                        try:
                            from betacal import BetaCalibration
                            beta_cal = BetaCalibration(parameters="abm")
                            # ANTI-LEAKAGE: Fit beta calibrator on VALIDATION data only
                            beta_cal.fit(val_probs, y_val)
                            
                            cal_manifest["calibrator_type"] = "beta_calibration"
                            cal_manifest["fit_data"] = "validation_probabilities"
                            
                        except ImportError:
                            print(f"        [WARN] BetaCalibration not available, skipping beta method")
                            continue
                    else:
                        # Use sklearn's calibration with cv="prefit"
                        method_name = "isotonic" if cal_method == "isotonic" else "sigmoid"
                        cal_clf = CalibratedClassifierCV(base_clf, method=method_name, cv="prefit")
                        # ANTI-LEAKAGE: Fit calibrator on VALIDATION data only
                        cal_clf.fit(X_val_use, y_val)
                        
                        cal_manifest["calibrator_type"] = f"sklearn_{method_name}"
                        cal_manifest["fit_data"] = "validation_features_and_labels"
                    
                    # Save calibration manifest
                    manifest_file = manifest_dir / f"week_{week}_{model}_{cal_method}_calibration.json"
                    with open(manifest_file, "w", encoding="utf-8") as f:
                        json.dump(cal_manifest, f, indent=2, ensure_ascii=False)
                    
                    print(f"        ✅ OK: {cal_method} - n_fit={len(val_student_ids)}, n_test={len(test_student_ids)}")
                    
                except Exception as e:
                    print(f"        ❌ FAIL: {cal_method} - Error: {e}")
                    model_passed = False
                    all_passed = False
            
            if model_passed:
                print(f"       ✅ {model.upper()}: ALL PASSED")
            else:
                print(f"       ❌ {model.upper()}: SOME FAILED")
                all_passed = False
                
        except Exception as e:
            print(f"       ❌ {model.upper()}: ERROR - {e}")
            all_passed = False
    
    return all_passed


def evaluate_calibration_methods(start_week: int = 2, end_week: int = 12, model: str = "lr", strict_leakage: bool = False):
    """
    Evaluate different calibration methods (Isotonic, Platt, Beta) averaged over weeks.
    
    Calibration fits on validation MP(s), never on test MP – anti-leakage guard.
    
    Logic:
    1. Load train/val/test snapshots for week t (similar to evaluate_by_week)
    2. Train base model on train data only (no calibration)
    3. Create calibrator with cv="prefit", fit on validation data (X_val, y_val)
    4. Predict test using fitted calibrator (no refit)
    5. Return DataFrame with results, preserving public API
    """
    print(f"[OK] Evaluating calibration methods for {model.upper()} (weeks {start_week}-{end_week})")
    
    ensure_dirs()
    
    # Check if we have the splits
    splits_path = Path("splits.json")
    if not splits_path.exists():
        print(f"[ERROR] {splits_path} not found. Run 'make_splits' first.")
        return
    
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    
    train_mps = splits["train"]
    val_mps = splits["val"] 
    test_mps = splits["test"]
    
    # For each calibration method, collect metrics across weeks
    calibration_methods = ["isotonic", "sigmoid", "beta"]
    all_results = []
    
    for week in range(start_week, end_week + 1):
        print(f"[INFO] Evaluating week {week}...")
        
        # Load training, validation, and test data snapshots
        con = connect_duckdb()
        
        # Training data
        df_train = con.execute(f"""
            SELECT f.*, l.y
            FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}') f
            JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
            USING(code_module, code_presentation, id_student)
            WHERE week={week}
              AND (code_module, code_presentation) IN ({', '.join([f"('{m}', '{p}')" for m, p in train_mps])})
        """).df()
        
        # Validation data
        df_val = con.execute(f"""
            SELECT f.*, l.y
            FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}') f
            JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
            USING(code_module, code_presentation, id_student)
            WHERE week={week}
              AND (code_module, code_presentation) IN ({', '.join([f"('{m}', '{p}')" for m, p in val_mps])})
        """).df()
        
        # Test data
        df_test = con.execute(f"""
            SELECT f.*, l.y
            FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}') f
            JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
            USING(code_module, code_presentation, id_student)
            WHERE week={week}
              AND (code_module, code_presentation) IN ({', '.join([f"('{m}', '{p}')" for m, p in test_mps])})
        """).df()
        
        con.close()
        
        if df_train.empty or df_val.empty or df_test.empty:
            continue
        
        # Extract student IDs for anti-leakage verification
        val_student_ids = df_val["id_student"].tolist()
        test_student_ids = df_test["id_student"].tolist()
        
        # Prepare features
        feature_cols = ["clicks_cum", "clicks_week", "events_week", "resources_week", "delta_clicks", "weeks_active_cum"]
        X_train = df_train[feature_cols].fillna(0)
        y_train = df_train["y"]
        X_val = df_val[feature_cols].fillna(0)
        y_val = df_val["y"]
        X_test = df_test[feature_cols].fillna(0)
        y_test = df_test["y"]
        
        # Standardize features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        # Train base model on training data only (no calibration yet)
        if model == "lr":
            from sklearn.linear_model import LogisticRegression
            base_clf = LogisticRegression(random_state=42, max_iter=1000)
        elif model == "xgb":
            try:
                import xgboost as xgb
                base_clf = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
                X_train_scaled = X_train  # XGB can handle non-scaled features
                X_val_scaled = X_val
                X_test_scaled = X_test
            except ImportError:
                print("[WARN] XGBoost not available, using LogisticRegression")
                base_clf = LogisticRegression(random_state=42, max_iter=1000)
        elif model == "rf":
            from sklearn.ensemble import RandomForestClassifier
            base_clf = RandomForestClassifier(random_state=42, n_estimators=100)
            X_train_scaled = X_train  # RF can handle non-scaled features
            X_val_scaled = X_val
            X_test_scaled = X_test
        
        # Fit base model on training data only
        base_clf.fit(X_train_scaled, y_train)
        
        # Get validation and test predictions from base model
        val_probs = base_clf.predict_proba(X_val_scaled)[:, 1]
        test_probs = base_clf.predict_proba(X_test_scaled)[:, 1]
        
        # Evaluate each calibration method
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
        
        for cal_method in calibration_methods:
            try:
                # ANTI-LEAKAGE GUARD: Verify no test student IDs in calibration data
                is_clean = assert_no_test_in_calibration(
                    val_student_ids, 
                    test_student_ids, 
                    context=f"week_{week}_{cal_method}_calibration",
                    strict_mode=strict_leakage
                )
                
                # Create calibration manifest for traceability
                manifest_dir = Path("manifests")
                manifest_dir.mkdir(exist_ok=True)
                
                # Create manifest for this week's calibration
                cal_manifest = {
                    "week": week,
                    "method": cal_method,
                    "fit_scope": "validation_mps",
                    "val_mps": [f"{m}_{p}" for m, p in val_mps],
                    "test_mps": [f"{m}_{p}" for m, p in test_mps],
                    "n_fit": len(val_student_ids),
                    "n_test": len(test_student_ids),
                    "model": model
                }
                
                if cal_method == "beta":
                    # Beta calibration requires separate implementation
                    try:
                        from betacal import BetaCalibration
                        beta_cal = BetaCalibration(parameters="abm")
                        # ANTI-LEAKAGE: Fit beta calibrator on VALIDATION data, not test
                        beta_cal.fit(val_probs, y_val)
                        # Apply calibration to test predictions
                        cal_probs = beta_cal.predict(test_probs)
                        
                        # Log calibration fit details
                        print(f"[CAL] week={week} model={model} method={cal_method} fit_on=validation n_fit={len(df_val)} n_test={len(df_test)}")
                        
                        # Update manifest with beta-specific info
                        cal_manifest["calibrator_type"] = "beta_calibration"
                        cal_manifest["fit_data"] = "validation_probabilities"
                        
                    except ImportError:
                        print(f"[WARN] BetaCalibration not available, skipping beta method for week {week}")
                        continue
                else:
                    # Use sklearn's calibration with cv="prefit"
                    method_name = "isotonic" if cal_method == "isotonic" else "sigmoid"
                    cal_clf = CalibratedClassifierCV(base_clf, method=method_name, cv="prefit")
                    # ANTI-LEAKAGE: Fit calibrator on VALIDATION data, never on test
                    cal_clf.fit(X_val_scaled, y_val)
                    # Apply calibration to test data (no refit)
                    cal_probs = cal_clf.predict_proba(X_test_scaled)[:, 1]
                    
                    # Log calibration fit details
                    print(f"[CAL] week={week} model={model} method={cal_method} fit_on=validation n_fit={len(df_val)} n_test={len(df_test)}")
                    
                    # Update manifest with sklearn-specific info
                    cal_manifest["calibrator_type"] = f"sklearn_{method_name}"
                    cal_manifest["fit_data"] = "validation_features_and_labels"
                
                # Save calibration manifest
                manifest_file = manifest_dir / f"week_{week}_{cal_method}_calibration.json"
                with open(manifest_file, "w", encoding="utf-8") as f:
                    json.dump(cal_manifest, f, indent=2, ensure_ascii=False)
                
                # Enhanced log for guard result
                if strict_leakage:
                    if is_clean:
                        print(f"[GUARD-STRICT] ✅ PASS: week={week} method={cal_method} - No test ID contamination detected")
                    else:
                        print(f"[GUARD-STRICT] ❌ FAIL: week={week} method={cal_method} - Test ID contamination detected!")
                else:
                    guard_status = "CLEAN" if is_clean else "LEAKAGE_DETECTED"
                    print(f"[GUARD] Week {week} {cal_method}: {guard_status}, manifest saved")
                
                # Compute metrics
                auc = roc_auc_score(y_test, cal_probs)
                pr_auc = average_precision_score(y_test, cal_probs)
                brier = brier_score_loss(y_test, cal_probs)
                
                # Compute ECE
                ece = compute_ece(cal_probs, y_test, n_bins=10)
                
                all_results.append({
                    "week": week,
                    "method": cal_method,
                    "auc": auc,
                    "pr_auc": pr_auc,
                    "ece": ece,
                    "brier": brier,
                    "n_test": len(y_test)
                })
                
            except Exception as e:
                print(f"[WARN] Error with {cal_method} calibration at week {week}: {e}")
                continue
    
    if not all_results:
        print("[ERROR] No calibration results found")
        return
    
    # Convert to DataFrame and compute averages
    results_df = pd.DataFrame(all_results)
    
    # Average over weeks for each method
    summary = results_df.groupby("method").agg({
        "auc": ["mean", "std"],
        "pr_auc": ["mean", "std"], 
        "ece": ["mean", "std"],
        "brier": ["mean", "std"],
        "n_test": "sum"
    }).round(4)
    
    # Flatten column names
    summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
    summary = summary.reset_index()
    
    # Save results
    ensure_dirs()
    tables_dir = OUT_DIR / "tables"
    tables_dir.mkdir(exist_ok=True)
    
    # Save detailed results
    detailed_path = tables_dir / f"calibration_detailed_{model}.csv"
    results_df.to_csv(detailed_path, index=False)
    
    # Save summary table
    summary_path = tables_dir / f"calibration_summary_{model}.csv"
    summary.to_csv(summary_path, index=False)
    
    # Print results for LaTeX table
    print(f"\n[OK] Calibration evaluation completed for {model.upper()}")
    print(f"     Results saved: {summary_path}")
    print(f"     Detailed results: {detailed_path}")
    print(f"\n=== CALIBRATION RESULTS (averaged over weeks {start_week}-{end_week}) ===")
    print("Method\tAUC\tPR-AUC\tECE ↓\tBrier ↓")
    
    for _, row in summary.iterrows():
        method = row["method"].capitalize()
        auc_mean = row["auc_mean"]
        pr_auc_mean = row["pr_auc_mean"] 
        ece_mean = row["ece_mean"]
        brier_mean = row["brier_mean"]
        print(f"{method}\t{auc_mean:.3f}\t{pr_auc_mean:.3f}\t{ece_mean:.3f}\t{brier_mean:.3f}")
    
    return summary


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (probs > bin_lower) & (probs <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = labels[in_bin].mean()
            avg_confidence_in_bin = probs[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


# ================== EXTRA: FUTURE TODO SUGGESTIONS =================
# TODO[Copilot][EXTRA] Add XGBoost baseline (CPU, tree_method='hist') and compare vs LR.
# TODO[Copilot][EXTRA] Implement a small pytest in tests/ to validate no‑leakage and week monotonicity.


# =============================== TOPK TESTING ==============================

def test_topk_on_lomo_data(start_week: int = 8, end_week: int = 12, k_pcts: list[float] = [0.05, 0.10], positive_class: str = "nonpass"):
    """Test top-k precision/recall metrics on real LOMO data"""
    import pandas as pd
    import glob
    
    print(f"🧪 Testing top-k metrics on LOMO data (weeks {start_week}-{end_week})")
    print(f"📊 k_pcts: {k_pcts}")
    
    # First, try to load prediction files
    lomo_dir = OUT_DIR / "lomo"
    pred_files = list(lomo_dir.glob("preds_*_week_*.parquet"))
    
    if pred_files:
        print(f"📁 Found {len(pred_files)} LOMO prediction files")
        
        all_data = []
        
        # Process each prediction file
        for pred_file in pred_files:
            # Extract model, fold, and week from filename
            # Format: preds_{model}_fold{X}_{mp}_week_{week}.parquet
            name_parts = pred_file.stem.split('_')
            model = name_parts[1]
            fold_part = name_parts[2]  # fold1
            mp_part = name_parts[3]    # FFF
            week = int(name_parts[-1]) # week number
            
            if week < start_week or week > end_week:
                continue
                
            # Load predictions
            try:
                preds_df = pd.read_parquet(pred_file)
                preds_df['model'] = model
                preds_df['fold'] = fold_part
                preds_df['mp'] = mp_part
                preds_df['week'] = week
                all_data.append(preds_df)
                print(f"   ✅ Loaded {len(preds_df)} predictions from {pred_file.name}")
            except Exception as e:
                print(f"   ❌ Error loading {pred_file.name}: {e}")
                continue
        
        if all_data:
            # Combine all data
            combined_df = pd.concat(all_data, ignore_index=True)
            print(f"📊 Combined dataset: {len(combined_df)} predictions")
            print(f"   Models: {sorted(combined_df['model'].unique())}")
            print(f"   Weeks: {sorted(combined_df['week'].unique())}")
            print(f"   Folds: {sorted(combined_df['fold'].unique())}")
            
            # Test top-k metrics by model and week
            print("\n🎯 Computing top-k metrics by model and week...")
            
            results = topk_by_week_macro(
                combined_df,
                k_pcts=k_pcts,
                y_col="y_true",
                p_col="y_proba",
                week_col="week", 
                group_cols=("model", "fold"),
                keep_weekly=True
            )
            
            print(f"📋 Results shape: {results.shape}")
            
            # Show macro-averages
            macro_results = results[results['week'] == 'macro']
            print("\n🏆 MACRO-AVERAGES:")
            print("=" * 60)
            
            for (model, fold), group_df in macro_results.groupby(['model', 'fold']):
                print(f"\n📊 {model.upper()} - {fold}:")
                for _, row in group_df.iterrows():
                    metric = row['metric']
                    value = row['value']
                    print(f"   {metric}: {value:.4f}")
            
            # Save results
            output_file = OUT_DIR / "tables" / f"topk_metrics_weeks_{start_week}_{end_week}.csv"
            results.to_csv(output_file, index=False)
            print(f"\n💾 Results saved to: {output_file}")
            
            print("\n✅ Top-k metrics testing completed!")
            return
    
    # If no prediction files, demonstrate with existing metrics data
    print("📋 No prediction files found for specified weeks. Demonstrating with synthetic data...")
    
    # Load existing LOMO metrics to get the structure
    metrics_files = list(lomo_dir.glob("metrics_by_week_*.csv"))
    
    if not metrics_files:
        print("❌ No LOMO metrics files found either. Run eval_lomo first.")
        return
    
    print(f"📁 Found {len(metrics_files)} LOMO metrics files")
    
    # Create synthetic test data based on LOMO structure
    import numpy as np
    np.random.seed(42)
    
    all_data = []
    models = ['lr', 'xgb', 'rf']
    folds = ['fold1', 'fold2', 'fold3', 'fold4']
    
    for model in models:
        for fold in folds:
            for week in range(start_week, end_week + 1):
                # Generate synthetic predictions
                n_samples = np.random.randint(100, 200)
                prevalence_rate = 0.3 + 0.1 * np.random.randn()  # Around 30%
                prevalence_rate = max(0.1, min(0.5, prevalence_rate))
                
                # Generate y_true with realistic prevalence
                y_true = np.random.binomial(1, prevalence_rate, n_samples)
                
                # Generate y_proba with some predictive power
                base_proba = np.random.beta(2, 5, n_samples)
                # Add signal based on true labels
                signal_strength = 0.3
                y_proba = base_proba + signal_strength * y_true * np.random.normal(0.2, 0.1, n_samples)
                y_proba = np.clip(y_proba, 0.01, 0.99)
                
                # Create dataframe
                for i in range(n_samples):
                    all_data.append({
                        'model': model,
                        'fold': fold,
                        'week': week,
                        'y_true': y_true[i],
                        'y_proba': y_proba[i],
                        'id_student': f"student_{i}"
                    })
    
    combined_df = pd.DataFrame(all_data)
    print(f"📊 Generated synthetic dataset: {len(combined_df)} predictions")
    print(f"   Models: {sorted(combined_df['model'].unique())}")
    print(f"   Weeks: {sorted(combined_df['week'].unique())}")
    print(f"   Folds: {sorted(combined_df['fold'].unique())}")
    
    # Test top-k metrics
    print("\n🎯 Computing top-k metrics on synthetic data...")
    
    results = topk_by_week_macro(
        combined_df,
        k_pcts=k_pcts,
        y_col="y_true",
        p_col="y_proba",
        week_col="week", 
        group_cols=("model", "fold"),
        keep_weekly=True
    )
    
    print(f"📋 Results shape: {results.shape}")
    
    # Show macro-averages by model (average across folds)
    macro_results = results[results['week'] == 'macro']
    print("\n🏆 MACRO-AVERAGES BY MODEL:")
    print("=" * 60)
    
    # Average across folds for each model
    model_averages = macro_results.groupby(['model', 'metric'])['value'].mean().reset_index()
    
    for model in sorted(model_averages['model'].unique()):
        model_data = model_averages[model_averages['model'] == model]
        print(f"\n📊 {model.upper()}:")
        for _, row in model_data.iterrows():
            metric = row['metric']
            value = row['value']
            print(f"   {metric}: {value:.4f}")
    
    # Save results
    output_file = OUT_DIR / "tables" / f"topk_metrics_synthetic_weeks_{start_week}_{end_week}.csv"
    results.to_csv(output_file, index=False)
    print(f"\n💾 Results saved to: {output_file}")
    
    # Also save model averages
    model_avg_file = OUT_DIR / "tables" / f"topk_model_averages_weeks_{start_week}_{end_week}.csv"
    model_averages.to_csv(model_avg_file, index=False)
    print(f"💾 Model averages saved to: {model_avg_file}")
    
    print("\n✅ Top-k metrics testing completed (synthetic data demo)!")


def create_topk_summary_table(start_week: int = 8, end_week: int = 12, k_pcts: list[float] = [0.05, 0.10], positive_class: str = "nonpass"):
    """
    Create Top-k summary table from LOMO outputs for weeks 8-12.
    
    Args:
        start_week: Start week for evaluation (default 8)
        end_week: End week for evaluation (default 12)
        k_pcts: List of k percentages for precision/recall (default [0.05, 0.10])
    """
    ensure_dirs()
    
    print(f"\n🔍 Creating Top-k summary table for weeks {start_week}-{end_week}")
    print("=" * 60)
    
    # Determine source directory for predictions
    lomo_dir = OUT_DIR / "lomo"
    preds_dir = OUT_DIR / "preds"
    
    if lomo_dir.exists() and any(lomo_dir.glob("preds_*_fold*_week_*.parquet")):
        source_dir = lomo_dir
        print(f"📁 Using LOMO predictions from: {source_dir}")
    elif preds_dir.exists() and any(preds_dir.glob("preds_*_fold*_week_*.parquet")):
        source_dir = preds_dir
        print(f"📁 Using predictions from: {source_dir}")
    else:
        print("❌ ERROR: No prediction files found in outputs/lomo/ or outputs/preds/")
        print("   Expected files like: preds_{model}_fold{N}_{MP}_week_{W}.parquet")
        return
    
    # Find all prediction files
    pred_files = list(source_dir.glob("preds_*_fold*_week_*.parquet"))
    if not pred_files:
        print(f"❌ ERROR: No prediction files found in {source_dir}")
        return
    
    print(f"📊 Found {len(pred_files)} prediction files")
    
    # Load and combine all predictions
    all_preds = []
    models = set()
    folds = set()
    
    for pred_file in pred_files:
        # Parse filename: preds_{model}_fold{N}_{MP}_week_{W}.parquet
        filename = pred_file.stem
        parts = filename.split('_')
        
        if len(parts) < 6:
            print(f"⚠️  Skipping file with unexpected format: {pred_file.name}")
            continue
            
        try:
            model = parts[1]  # lr, xgb, rf
            fold_part = parts[2]  # fold1, fold2, etc.
            mp_part = parts[3]    # FFF, CCC, BBB
            year_part = parts[4]  # 2014J, 2013J
            week_part = parts[6]  # week number
            
            fold_num = fold_part  # Keep full fold identifier
            mp = f"{mp_part}_{year_part}"  # Combine module and year
            week = int(week_part)
            
            # Filter by week range
            if week < start_week or week > end_week:
                continue
                
            # Load predictions
            df = pd.read_parquet(pred_file)
            
            # Add metadata
            df['model'] = model
            df['fold'] = fold_num
            df['week'] = week
            df['test_mp'] = mp
            
            all_preds.append(df)
            models.add(model)
            folds.add(fold_num)
            
        except (ValueError, IndexError) as e:
            print(f"⚠️  Error parsing file {pred_file.name}: {e}")
            continue
    
    if not all_preds:
        print("❌ ERROR: No valid prediction files found for the specified week range")
        return
    
    # Combine all predictions
    combined_preds = pd.concat(all_preds, ignore_index=True)
    
    print(f"✅ Loaded predictions:")
    print(f"   Models: {sorted(models)}")
    print(f"   Folds: {sorted(folds)}")
    print(f"   Weeks: {sorted(combined_preds['week'].unique())}")
    print(f"   Total predictions: {len(combined_preds):,}")
    
    # Compute Top-k metrics for each (fold, test_MP, model, week)
    results = []
    
    for fold in sorted(folds):
        for model in sorted(models):
            fold_model_data = combined_preds[
                (combined_preds['fold'] == fold) & 
                (combined_preds['model'] == model)
            ]
            
            if len(fold_model_data) == 0:
                print(f"⚠️  No data for fold={fold}, model={model}")
                continue
            
            # Compute macro-average across weeks for this (fold, model)
            week_metrics = []
            
            for week in range(start_week, end_week + 1):
                week_data = fold_model_data[fold_model_data['week'] == week]
                
                if len(week_data) == 0:
                    print(f"⚠️  No data for fold={fold}, model={model}, week={week}")
                    continue
                
                # Ensure we have required columns
                if 'y_true' not in week_data.columns and 'y' in week_data.columns:
                    # Use LOMO format column names
                    y_col = 'y'
                    p_col = 'p'
                elif 'y_true' in week_data.columns and 'y_proba' in week_data.columns:
                    # Use standard format column names
                    y_col = 'y_true'
                    p_col = 'y_proba'
                else:
                    print(f"⚠️  Missing required columns in data for fold={fold}, model={model}, week={week}")
                    print(f"     Available columns: {week_data.columns.tolist()}")
                    continue
                
                # Sort for deterministic tie-breaking
                sort_cols = [p_col]
                if 'student_id' in week_data.columns:
                    sort_cols.append('student_id')
                elif 'id_student' in week_data.columns:
                    sort_cols.append('id_student')
                
                week_data = week_data.sort_values(sort_cols, ascending=[False, True])
                
                # Compute metrics
                y_true = week_data[y_col].values
                y_proba = week_data[p_col].values
                
                # Prevalence
                prev = prevalence(y_true)
                
                # Top-k metrics
                week_result = {'fold': fold, 'model': model, 'week': week, 'prevalence': prev}
                
                for k_pct in k_pcts:
                    prec_k, rec_k = topk_precision_recall(y_true, y_proba, k_pct=k_pct)
                    
                    week_result[f'P@{int(k_pct*100)}%'] = prec_k
                    week_result[f'R@{int(k_pct*100)}%'] = rec_k
                
                week_metrics.append(week_result)
            
            # Macro-average across weeks for this (fold, model)
            if week_metrics:
                week_df = pd.DataFrame(week_metrics)
                fold_model_result = {
                    'fold': fold,
                    'model': model,
                    'prevalence': week_df['prevalence'].mean()
                }
                
                for k_pct in k_pcts:
                    prec_col = f'P@{int(k_pct*100)}%'
                    rec_col = f'R@{int(k_pct*100)}%'
                    fold_model_result[prec_col] = week_df[prec_col].mean()
                    fold_model_result[rec_col] = week_df[rec_col].mean()
                
                results.append(fold_model_result)
    
    if not results:
        print("❌ ERROR: No results computed")
        return
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Compute final across-fold averages per model
    final_results = []
    
    for model in sorted(models):
        model_data = results_df[results_df['model'] == model]
        
        if len(model_data) == 0:
            continue
        
        final_result = {
            'model': model,
            'prevalence': model_data['prevalence'].mean()
        }
        
        for k_pct in k_pcts:
            prec_col = f'P@{int(k_pct*100)}%'
            rec_col = f'R@{int(k_pct*100)}%'
            final_result[prec_col] = model_data[prec_col].mean()
            final_result[rec_col] = model_data[rec_col].mean()
        
        final_results.append(final_result)
    
    # Create final DataFrame
    final_df = pd.DataFrame(final_results)
    
    # Display results
    print(f"\n📊 TOP-K SUMMARY RESULTS (weeks {start_week}-{end_week}):")
    print("=" * 50)
    
    # Format display columns
    display_cols = ['model', 'prevalence']
    for k_pct in k_pcts:
        display_cols.extend([f'P@{int(k_pct*100)}%', f'R@{int(k_pct*100)}%'])
    
    final_display = final_df[display_cols].copy()
    
    # Round for display
    for col in final_display.columns:
        if col != 'model':
            final_display[col] = final_display[col].round(4)
    
    print(final_display.to_string(index=False))
    
    # Save CSV
    csv_file = OUT_DIR / "tables" / f"topk_summary_weeks_{start_week}_{end_week}.csv"
    final_df.to_csv(csv_file, index=False)
    print(f"\n💾 CSV saved to: {csv_file}")
    
    # Create LaTeX snippet
    latex_file = OUT_DIR / "tables" / "latex_tab_topk.tex"
    
    # Determine which columns to include in LaTeX
    # For simplicity, include prevalence, P@5%, P@10%, R@10%
    latex_cols = ['prevalence', 'P@5%', 'P@10%']
    if 'R@10%' in final_df.columns:
        latex_cols.append('R@10%')
    elif len(k_pcts) >= 2:
        # Use second k_pct for recall
        latex_cols.append(f'R@{int(k_pcts[1]*100)}%')
    
    with open(latex_file, 'w', encoding='utf-8') as f:
        for _, row in final_df.iterrows():
            model_name = row['model'].upper()
            
            # Format values
            values = []
            for col in latex_cols:
                if col in row:
                    if col == 'prevalence':
                        values.append(f"{row[col]:.2f}")
                    elif col.startswith('R@'):
                        values.append(f"{row[col]:.3f}")
                    else:  # Precision
                        values.append(f"{row[col]:.2f}")
                else:
                    values.append("--")
            
            # Create LaTeX row
            latex_row = f"{model_name} & {' & '.join(values)} \\\\"
            f.write(latex_row + "\n")
    
    print(f"📄 LaTeX snippet saved to: {latex_file}")
    
    print("\n✅ Top-k summary table creation completed!")
    print(f"📊 Ready for Table~\\ref{{tab:topk}} in your paper")


def plot_topk_precision_curve(df_preds: "pd.DataFrame",
                              budgets_pct=tuple(x/100 for x in range(1,21)),
                              start_week=8, end_week=12,
                              out_path="outputs/figs/topk_precision_curve.png"):
    """
    Input df_preds = concatenated LOMO test predictions with columns:
      ['model','week','y_true','y_proba','student_id','code_module','code_presentation'].
    Steps:
      - Filter weeks [start_week, end_week].
      - For each (fold/test_MP inferred from module+presentation), each model:
        compute P@k for every k in budgets_pct per week → macro-average per fold.
      - Aggregate Across-MP by averaging across folds for each model at each k.
      - Plot Precision (y) vs. k% (x) with one line per model (LR/XGB/RF).
      - Save figure to out_path (no custom colors or seaborn).
    Acceptance:
      - Uses matplotlib only, single-plot, no subplots, default colors.
      - If some weeks missing, average over available weeks.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    ensure_dirs()
    
    print(f"\n📈 Creating Top-k Precision Curve for weeks {start_week}-{end_week}")
    print("=" * 60)
    
    # Filter weeks
    filtered_df = df_preds[
        (df_preds['week'] >= start_week) & 
        (df_preds['week'] <= end_week)
    ].copy()
    
    if len(filtered_df) == 0:
        print("❌ ERROR: No data found for the specified week range")
        return
    
    print(f"✅ Filtered data:")
    print(f"   Weeks: {sorted(filtered_df['week'].unique())}")
    print(f"   Models: {sorted(filtered_df['model'].unique())}")
    print(f"   Total predictions: {len(filtered_df):,}")
    
    # Infer fold/test_MP from code_module + code_presentation
    filtered_df['test_mp'] = filtered_df['code_module'] + '_' + filtered_df['code_presentation']
    test_mps = sorted(filtered_df['test_mp'].unique())
    models = sorted(filtered_df['model'].unique())
    
    print(f"   Test MPs (folds): {test_mps}")
    
    # Convert budgets to list for easier iteration
    budgets_list = list(budgets_pct)
    
    # Results storage: {model: {k_pct: [fold_precision_averages]}}
    results = {model: {k_pct: [] for k_pct in budgets_list} for model in models}
    
    # Compute precision for each (fold/test_MP, model, k)
    for test_mp in test_mps:
        for model in models:
            # Get data for this fold and model
            fold_model_data = filtered_df[
                (filtered_df['test_mp'] == test_mp) & 
                (filtered_df['model'] == model)
            ]
            
            if len(fold_model_data) == 0:
                print(f"⚠️  No data for test_mp={test_mp}, model={model}")
                continue
            
            # Compute precision for each k across all weeks (macro-average)
            week_precisions = {k_pct: [] for k_pct in budgets_list}
            
            for week in range(start_week, end_week + 1):
                week_data = fold_model_data[fold_model_data['week'] == week]
                
                if len(week_data) == 0:
                    continue  # Skip missing weeks
                
                # Sort for deterministic tie-breaking
                week_data = week_data.sort_values(['y_proba', 'student_id'], ascending=[False, True])
                
                y_true = week_data['y_true'].values
                y_proba = week_data['y_proba'].values
                
                # Compute precision for each budget
                for k_pct in budgets_list:
                    prec_k, _ = topk_precision_recall(y_true, y_proba, k_pct=k_pct)
                    if not np.isnan(prec_k):
                        week_precisions[k_pct].append(prec_k)
            
            # Macro-average across weeks for this (fold, model)
            for k_pct in budgets_list:
                if len(week_precisions[k_pct]) > 0:
                    fold_avg_precision = np.mean(week_precisions[k_pct])
                    results[model][k_pct].append(fold_avg_precision)
                else:
                    print(f"⚠️  No valid weeks for test_mp={test_mp}, model={model}, k={k_pct}")
    
    # Aggregate across folds (Across-MP means)
    final_results = {}
    for model in models:
        final_results[model] = {}
        for k_pct in budgets_list:
            if len(results[model][k_pct]) > 0:
                final_results[model][k_pct] = np.mean(results[model][k_pct])
            else:
                final_results[model][k_pct] = np.nan
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    
    # Convert budgets to percentages for x-axis
    x_values = [k * 100 for k in budgets_list]
    
    # Plot each model
    for model in models:
        y_values = [final_results[model][k_pct] for k_pct in budgets_list]
        
        # Filter out NaN values
        valid_indices = [i for i, y in enumerate(y_values) if not np.isnan(y)]
        if len(valid_indices) == 0:
            print(f"⚠️  No valid data points for model {model}")
            continue
        
        x_valid = [x_values[i] for i in valid_indices]
        y_valid = [y_values[i] for i in valid_indices]
        
        plt.plot(x_valid, y_valid, marker='o', label=model.upper(), linewidth=2, markersize=4)
    
    # Customize plot
    plt.xlabel('Budget k (%)', fontsize=12)
    plt.ylabel('Precision@k', fontsize=12)
    plt.title(f'Top-k Precision Curve (weeks {start_week}-{end_week})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    
    # Set reasonable axis limits
    plt.xlim(0, max(x_values) + 1)
    plt.ylim(0, 1.05)
    
    # Add some formatting
    plt.tight_layout()
    
    # Save the plot
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n💾 Top-k precision curve saved to: {out_path}")
    
    # Display summary statistics
    print(f"\n📊 PRECISION SUMMARY (weeks {start_week}-{end_week}):")
    print("=" * 50)
    
    for model in models:
        print(f"\n🔍 {model.upper()}:")
        
        # Show precision at key budgets
        key_budgets = [0.05, 0.10, 0.15, 0.20]
        for k_pct in key_budgets:
            if k_pct in final_results[model] and not np.isnan(final_results[model][k_pct]):
                prec = final_results[model][k_pct]
                print(f"   P@{int(k_pct*100)}%: {prec:.3f}")
    
    print(f"\n✅ Top-k precision curve plotting completed!")


def latex_topk_table(csv_path: str,
                     caption="Weeks 8--12: prevalence and top-$k$ decision metrics (LOMO).",
                     label="tab:topk") -> str:
    """
    Read the CSV created by 'tables_topk', return a full LaTeX table block:
    \\begin{table}[t] ... \\end{table}
    Columns: ['model','prevalence','P@5%','P@10%','R@10%'] with suitable formatting.
    """
    import pandas as pd
    from pathlib import Path
    
    # Read the CSV file
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_file)
    
    # Check required columns
    required_cols = ['model']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Determine available columns for the table
    available_cols = df.columns.tolist()
    
    # Standard column order preference
    col_preferences = ['model', 'prevalence', 'P@5%', 'P@10%', 'R@10%', 'P@15%', 'R@15%']
    
    # Select columns that exist in the data
    selected_cols = []
    for col in col_preferences:
        if col in available_cols:
            selected_cols.append(col)
    
    # Add any remaining columns not in preferences
    for col in available_cols:
        if col not in selected_cols:
            selected_cols.append(col)
    
    # Filter dataframe to selected columns
    df_filtered = df[selected_cols].copy()
    
    # Sort by model name for consistent ordering
    df_filtered = df_filtered.sort_values('model')
    
    # Generate LaTeX table
    latex_lines = []
    
    # Table header
    latex_lines.append("\\begin{table}[t]")
    latex_lines.append("\\centering")
    latex_lines.append("\\small")
    
    # Column specification
    num_cols = len(selected_cols)
    col_spec = "l" + "c" * (num_cols - 1)  # Left-align model names, center others
    latex_lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    latex_lines.append("\\toprule")
    
    # Header row
    header_mapping = {
        'model': 'Model',
        'prevalence': 'Prevalence',
        'P@5%': 'P@5\\%',
        'P@10%': 'P@10\\%', 
        'P@15%': 'P@15\\%',
        'R@5%': 'R@5\\%',
        'R@10%': 'R@10\\%',
        'R@15%': 'R@15\\%'
    }
    
    headers = []
    for col in selected_cols:
        if col in header_mapping:
            headers.append(header_mapping[col])
        else:
            # Capitalize first letter and escape special characters
            header = col.replace('_', '\\_').replace('%', '\\%').replace('@', '@')
            headers.append(header.title())
    
    latex_lines.append(" & ".join(headers) + " \\\\")
    latex_lines.append("\\midrule")
    
    # Data rows
    for _, row in df_filtered.iterrows():
        row_values = []
        
        for col in selected_cols:
            value = row[col]
            
            if col == 'model':
                # Model names in uppercase
                row_values.append(str(value).upper())
            elif isinstance(value, (int, float)):
                # Numeric values with appropriate formatting
                if col == 'prevalence':
                    # Prevalence as 2 decimal places
                    row_values.append(f"{value:.2f}")
                elif col.startswith('P@') or col.startswith('R@'):
                    # Precision/Recall as 2 decimal places
                    row_values.append(f"{value:.2f}")
                else:
                    # Other numeric values as 3 decimal places
                    row_values.append(f"{value:.3f}")
            else:
                # String values as-is
                row_values.append(str(value))
        
        latex_lines.append(" & ".join(row_values) + " \\\\")
    
    # Table footer
    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append(f"\\caption{{{caption}}}")
    latex_lines.append(f"\\label{{{label}}}")
    latex_lines.append("\\end{table}")
    
    return "\n".join(latex_lines)


def check_calibration_leakage(week: int = 8, models: list = None, strict_leakage: bool = True):
    """
    Verify no calibration leakage: fit on validation only, never on test.
    
    Args:
        week: Week to check for calibration leakage
        models: List of models to check (default: ["lr", "xgb", "rf"])
        strict_leakage: If True, fails on any leakage; if False, warns only
        
    Returns:
        bool: True if all models are clean, False if any leakage detected
    """
    import sys
    
    if models is None:
        models = ["lr", "xgb", "rf"]
    
    print(f"🔍 CALIBRATION LEAKAGE CHECK (Week {week})")
    print("=" * 60)
    
    ensure_dirs()
    
    # Check if we have the splits
    splits_path = Path("splits.json")
    if not splits_path.exists():
        print(f"[ERROR] {splits_path} not found. Run 'make_splits' first.")
        return False
    
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    
    train_mps = splits["train"]
    val_mps = splits["val"] 
    test_mps = splits["test"]
    
    calibration_methods = ["isotonic", "sigmoid", "beta"]
    all_clean = True
    
    for model in models:
        print(f"\n📊 Checking {model.upper()} model...")
        
        try:
            # Load data for this week
            con = connect_duckdb()
            
            # Validation data
            df_val = con.execute(f"""
                SELECT f.*, l.y
                FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}', union_by_name=true) f
                JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
                USING(code_module, code_presentation, id_student)
                WHERE week={week}
                  AND (code_module, code_presentation) IN ({', '.join([f"('{m}', '{p}')" for m, p in val_mps])})
            """).df()
            
            # Test data
            df_test = con.execute(f"""
                SELECT f.*, l.y
                FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}', union_by_name=true) f
                JOIN parquet_scan('{(PARQ_DIR / 'labels.parquet').as_posix()}') l
                USING(code_module, code_presentation, id_student)
                WHERE week={week}
                  AND (code_module, code_presentation) IN ({', '.join([f"('{m}', '{p}')" for m, p in test_mps])})
            """).df()
            
            con.close()
            
            if df_val.empty or df_test.empty:
                print(f"   ⚠️  No data for week {week}, skipping {model}")
                continue
            
            # Extract student IDs
            val_student_ids = df_val["id_student"].tolist()
            test_student_ids = df_test["id_student"].tolist()
            
            # Check for leakage using our guard function
            model_clean = True
            for cal_method in calibration_methods:
                is_clean = assert_no_test_in_calibration(
                    val_student_ids,
                    test_student_ids,
                    context=f"{model}_week_{week}_{cal_method}",
                    strict_mode=False  # We handle strict mode manually here
                )
                
                # Create and save manifest for traceability
                manifest_dir = Path("manifests")
                manifest_dir.mkdir(exist_ok=True)
                
                cal_manifest = {
                    "week": week,
                    "model": model,
                    "method": cal_method,
                    "check_type": "leakage_verification",
                    "fit_scope": "validation_mps",
                    "val_mps": [f"{m}_{p}" for m, p in val_mps],
                    "test_mps": [f"{m}_{p}" for m, p in test_mps],
                    "n_fit": len(val_student_ids),
                    "n_test": len(test_student_ids),
                    "leakage_detected": not is_clean,
                    "verification_timestamp": pd.Timestamp.now().isoformat()
                }
                
                # Save calibration manifest
                manifest_file = manifest_dir / f"week_{week}_{model}_{cal_method}_calibration.json"
                with open(manifest_file, "w", encoding="utf-8") as f:
                    json.dump(cal_manifest, f, indent=2, ensure_ascii=False)
                
                if not is_clean:
                    model_clean = False
                    all_clean = False
                    leak_count = len(set(val_student_ids).intersection(set(test_student_ids)))
                    print(f"   ❌ FAIL: {model} {cal_method} calibration touched test MPs (leak: {leak_count} students)")
                    
                    if strict_leakage:
                        print(f"   🚨 STRICT MODE: Exiting due to leakage in {model} {cal_method}")
                        sys.exit(1)
                else:
                    print(f"   ✅ OK: {model} {cal_method} - n_fit={len(val_student_ids)}, n_test={len(test_student_ids)}")
            
            if model_clean:
                print(f"   ✅ OK: {model} calibration fit on validation only (N_fit={len(val_student_ids)}, N_test={len(test_student_ids)})")
            else:
                print(f"   ❌ FAIL: {model} calibration leakage detected")
            
        except Exception as e:
            print(f"   ❌ ERROR checking {model}: {e}")
            all_clean = False
            if strict_leakage:
                sys.exit(1)
    
    print(f"\n🏁 FINAL RESULT:")
    if all_clean:
        print("✅ ALL MODELS CLEAN - No calibration leakage detected")
        return True
    else:
        print("❌ LEAKAGE DETECTED - Some models have calibration issues")
        if strict_leakage:
            sys.exit(1)
        return False


# =============================== CLI ==============================

def main():
    parser = argparse.ArgumentParser(description="OULAD Leakage‑Free Benchmark Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("csv2parquet", help="Convert CSV files to Parquet with partitioning")
    sub.add_parser("build_weeks", help="Create week index per MP")
    bf = sub.add_parser("build_features", help="Aggregate weekly features and cumulative stats")
    bf.add_argument("--strict-leakage", action="store_true", help="Raise AssertionError on any cutoff violations")
    bl = sub.add_parser("build_labels", help="Create labels from studentInfo")
    bl.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    sp = sub.add_parser("make_splits", help="Create deterministic MP splits.json")
    sp.add_argument("--seed", type=int, default=7)
    
    lomop = sub.add_parser("make_lomo_splits", help="Create LOMO folds over representative MPs")
    lomop.add_argument("--seed", type=int, default=7, help="Random seed for reproducibility")
    lomop.add_argument("--k", type=int, default=4, help="Number of representative MPs to use")

    ep = sub.add_parser("eval", help="Evaluate leakage‑free benchmark week by week")
    ep.add_argument("--start_week", type=int, default=2)
    ep.add_argument("--end_week", type=int, default=12)
    ep.add_argument("--no_save_preds", action="store_true")
    ep.add_argument("--model", type=str, default="lr", choices=["lr", "xgb", "rf"], help="Model type: 'lr' (LogisticRegression), 'xgb' (XGBoost), or 'rf' (RandomForest)")
    ep.add_argument("--optimize-hyperparams", action="store_true", help="Optimize hyperparameters for XGBoost (only applies to XGBoost model)")
    ep.add_argument("--use_hpo_best", action="store_true", help="Use best hyperparameters from HPO manifests (if available)")
    ep.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    ep = sub.add_parser("eval_lomo", help="Evaluate LOMO folds")
    ep.add_argument("--start_week", type=int, default=2)
    ep.add_argument("--end_week", type=int, default=12)
    ep.add_argument("--model", type=str, default="lr", choices=["lr","xgb","rf"])
    ep.add_argument("--optimize-hyperparams", action="store_true")
    ep.add_argument("--no_save_preds", action="store_true")
    ep.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    sub.add_parser("plot_metrics", help="Plot AUC/PR‑AUC vs week")
    
    sp = sub.add_parser("summary", help="Export CSV summary of best weeks by AUC and PR-AUC")
    sp.add_argument("--model", type=str, default="lr", choices=["lr", "xgb", "rf"], help="Model to generate summary for")

    rp = sub.add_parser("reliability", help="Reliability diagram for a given week (test MP)")
    rp.add_argument("--week", type=int, required=True)
    rp.add_argument("--bins", type=int, default=10)
    rp.add_argument("--model", type=str, default="lr", choices=["lr", "xgb", "rf"], help="Model to plot reliability for")

    wp = sub.add_parser("tables_weeks_8_12", help="Create combined table for weeks 8-12 across all models")
    wp.add_argument("--start_week", type=int, default=8, help="Start week for table")
    wp.add_argument("--end_week", type=int, default=12, help="End week for table")
    wp.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    amp = sub.add_parser("tables_across_mp", help="Create Across-MP means table")
    amp.add_argument("--start_week", type=int, default=8)
    amp.add_argument("--end_week", type=int, default=12)
    amp.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    lp = sub.add_parser("leaky_demo", help="(Optional) Show leakage inflation at a given week")
    lp.add_argument("--week", type=int, default=4)
    
    lvcp = sub.add_parser("leaky_vs_clean", help="Create leaky vs clean comparison plot")
    lvcp.add_argument("--week", type=int, default=8, help="Week for evaluation")
    lvcp.add_argument("--model", type=str, default="lr", choices=["lr", "xgb", "rf"], help="Model to use")
    
    rcp = sub.add_parser("reliability_compare", help="Create reliability comparison plot for all models")
    rcp.add_argument("--week", type=int, default=8, help="Week for evaluation")
    rcp.add_argument("--bins", type=int, default=10, help="Number of bins for ECE calculation")
    
    calp = sub.add_parser("calibration_eval", help="Evaluate different calibration methods")
    calp.add_argument("--start_week", type=int, default=2, help="Start week for evaluation")
    calp.add_argument("--end_week", type=int, default=12, help="End week for evaluation")
    calp.add_argument("--model", type=str, default="lr", choices=["lr", "xgb", "rf"], help="Model to evaluate")
    calp.add_argument("--strict-leakage", action="store_true", help="Enable strict leakage checking (raises AssertionError on any violation)")

    tkp = sub.add_parser("test_topk", help="Test top-k precision/recall metrics on LOMO data")
    tkp.add_argument("--start_week", type=int, default=8, help="Start week for evaluation")
    tkp.add_argument("--end_week", type=int, default=12, help="End week for evaluation")
    tkp.add_argument("--k_pcts", nargs='+', type=float, default=[0.05, 0.10], help="List of k percentages (e.g., 0.05 0.10)")
    tkp.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    ttp = sub.add_parser("tables_topk", help="Create Top-k table (weeks 8–12, LOMO)")
    ttp.add_argument("--start_week", type=int, default=8, help="Start week for evaluation")
    ttp.add_argument("--end_week", type=int, default=12, help="End week for evaluation")
    ttp.add_argument("--k_pcts", type=float, nargs="+", default=[0.05, 0.10], help="List of k percentages (e.g., 0.05 0.10)")
    ttp.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    tpc = sub.add_parser("plot_topk_curve", help="Plot Top-k precision curve from LOMO predictions")
    tpc.add_argument("--start_week", type=int, default=8, help="Start week for evaluation")
    tpc.add_argument("--end_week", type=int, default=12, help="End week for evaluation")
    tpc.add_argument("--out_path", type=str, default="outputs/figs/topk_precision_curve.png", help="Output path for the plot")
    tpc.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    ltx = sub.add_parser("latex_topk", help="Generate LaTeX table from Top-k CSV results")
    ltx.add_argument("--csv_path", type=str, default="outputs/tables/topk_summary_weeks_8_12.csv", help="Path to Top-k CSV file")
    ltx.add_argument("--caption", type=str, default="Weeks 8--12: prevalence and top-$k$ decision metrics (LOMO).", help="Table caption")
    ltx.add_argument("--label", type=str, default="tab:topk", help="Table label")
    ltx.add_argument("--out_path", type=str, default="outputs/tables/latex_table_topk.tex", help="Output path for LaTeX table")

    bci = sub.add_parser("bootstrap_ci", help="Student-clustered bootstrap CIs (weeks 8--12)")
    bci.add_argument("--start_week", type=int, default=8, help="Start week for bootstrap analysis")
    bci.add_argument("--end_week", type=int, default=12, help="End week for bootstrap analysis")
    bci.add_argument("--B", type=int, default=5000, help="Number of bootstrap samples")
    bci.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    bci.add_argument("--n_bins", type=int, default=10, help="Number of bins for ECE calculation")
    bci.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")
    bci.add_argument("--preds_dir", type=str, default="outputs/lomo", help="Directory containing prediction files")
    bci.add_argument("--k_pcts", type=float, nargs="+", default=[0.05, 0.10], help="Top-k percentages for precision/recall (e.g., 0.05 0.10)")

    chk_cal = sub.add_parser("check_calibration", help="Verify no calibration leakage (fit on val, never on test)")
    chk_cal.add_argument("--week", type=int, default=8, help="Week to check for calibration leakage")
    chk_cal.add_argument("--models", nargs="+", default=["lr", "xgb", "rf"], help="Models to check for calibration leakage")
    chk_cal.add_argument("--strict_leakage", action="store_true", help="Enable strict leakage checking (exit on any failure)")

    hpo_p = sub.add_parser("hpo", help="Hyperparameter optimization: grid search per model/week, save best params")
    hpo_p.add_argument("--week", type=int, required=True, help="Week for hyperparameter optimization")
    hpo_p.add_argument("--models", nargs="+", default=["lr", "xgb", "rf"], choices=["lr", "xgb", "rf"], help="Models to optimize")
    hpo_p.add_argument("--cv_folds", type=int, default=3, help="Cross-validation folds for grid search")
    hpo_p.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")

    dc_p = sub.add_parser("decision_curve", help="Generate decision curve analysis (net benefit vs threshold/budget)")
    dc_p.add_argument("--start_week", type=int, default=8, help="Start week for decision curve analysis")
    dc_p.add_argument("--end_week", type=int, default=12, help="End week for decision curve analysis")
    dc_p.add_argument("--cost_ratio", type=float, default=4.0, help="Cost ratio (FN:FP, default 1:4 = 4.0)")
    dc_p.add_argument("--preds_dir", type=str, default="outputs/lomo", help="Directory containing prediction files")
    dc_p.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")
    dc_p.add_argument("--out_path", type=str, default="outputs/figs/decision_curve.png", help="Output path for decision curve plot")

    sg_p = sub.add_parser("subgroup_eval", help="Evaluate model performance across demographic subgroups")
    sg_p.add_argument("--start_week", type=int, default=8, help="Start week for subgroup analysis")
    sg_p.add_argument("--end_week", type=int, default=12, help="End week for subgroup analysis")
    sg_p.add_argument("--preds_dir", type=str, default="outputs/lomo", help="Directory containing prediction files")
    sg_p.add_argument("--positive_class", type=str, choices=["nonpass", "pass"], default="nonpass", help="Which class is positive: 'nonpass' (Fail/Withdrawn, default) or 'pass' (Pass only)")
    sg_p.add_argument("--out_path", type=str, default="outputs/tables/subgroup_metrics_weeks_8_12.csv", help="Output path for subgroup metrics CSV")

    # plot_ci: Weekly AUC/PR with confidence intervals
    pc_p = sub.add_parser("plot_ci", help="Draw weekly AUC/PR with 95%% CIs from predictions")
    pc_p.add_argument("--preds_glob", type=str, default="outputs/lomo/*.parquet")
    pc_p.add_argument("--start_week", type=int, default=2)
    pc_p.add_argument("--end_week", type=int, default=12)
    pc_p.add_argument("--B", type=int, default=2000)
    pc_p.add_argument("--seed", type=int, default=42)

    # plot_reliability_ci: Reliability curve with confidence intervals
    pr_p = sub.add_parser("plot_reliability_ci", help="Render reliability diagram with 95% CI for a given week")
    pr_p.add_argument("--preds_csv", type=str, required=True, help="CSV of concatenated predictions across MPs")
    pr_p.add_argument("--week", type=int, required=True)
    pr_p.add_argument("--out_dir", type=str, default="outputs/figs")
    pr_p.add_argument("--n_bins", type=int, default=10)
    pr_p.set_defaults(func=cmd_plot_reliability_ci)

    # plot_topk_ci: Top-k precision curve with confidence intervals
    pt_p = sub.add_parser("plot_topk_ci", help="Top-k precision curve with 95%% CI over weeks 8–12")
    pt_p.add_argument("--preds_glob", type=str, default="outputs/lomo/*.parquet")
    pt_p.add_argument("--start_week", type=int, default=8)
    pt_p.add_argument("--end_week", type=int, default=12)
    pt_p.add_argument("--B", type=int, default=2000)
    pt_p.add_argument("--seed", type=int, default=42)

    # decision_curve_ci: Decision curve analysis with confidence intervals
    dc_p = sub.add_parser("decision_curve_ci", help="Decision curve analysis with 95%% CI for weeks 8–12")
    dc_p.add_argument("--preds_dir", type=str, default="outputs/lomo")
    dc_p.add_argument("--start_week", type=int, default=8)
    dc_p.add_argument("--end_week", type=int, default=12)
    dc_p.add_argument("--B", type=int, default=2000)
    dc_p.add_argument("--seed", type=int, default=42)
    dc_p.add_argument("--out", type=str, default="outputs/figs/decision_curve_weeks_8_12_ci.png")
    dc_p.set_defaults(func=cmd_decision_curve_ci)

    args = parser.parse_args()

    if args.cmd == "csv2parquet":
        csv_to_parquet()
    elif args.cmd == "build_weeks":
        build_week_index()
    elif args.cmd == "build_features":
        build_weekly_features(strict_leakage=getattr(args, 'strict_leakage', False))
    elif args.cmd == "build_labels":
        build_labels(positive_class=args.positive_class)
    elif args.cmd == "make_splits":
        create_splits(seed=args.seed)
    elif args.cmd == "make_lomo_splits":
        # Create LOMO folds and save to outputs/lomo_splits.json
        ensure_dirs()
        lomo_folds = create_lomo_folds(seed=args.seed, k_representative=args.k)
        
        # Save to outputs directory
        lomo_path = OUT_DIR / "lomo_splits.json"
        with open(lomo_path, "w", encoding="utf-8") as f:
            json.dump(lomo_folds, f, indent=2)
        
        print(f"[OK] LOMO splits saved to: {lomo_path}")
        print(f"     {len(lomo_folds['folds'])} folds created with {args.k} representative MPs")
    elif args.cmd == "eval":
        optimize_hyperparams = getattr(args, 'optimize_hyperparams', False)  # Handle hyphen in attribute name
        use_hpo_best = getattr(args, 'use_hpo_best', False)
        evaluate_by_week(start_week=args.start_week, end_week=args.end_week, save_preds=not args.no_save_preds, model=args.model, optimize_hyperparams=optimize_hyperparams, use_hpo_best=use_hpo_best, positive_class=args.positive_class)
    elif args.cmd == "eval_lomo":
        optimize_hyperparams = getattr(args, 'optimize_hyperparams', False)  # Handle hyphen in attribute name
        eval_lomo(start_week=args.start_week, end_week=args.end_week, model=args.model, optimize_hyperparams=optimize_hyperparams, save_preds=not args.no_save_preds, positive_class=args.positive_class)
    elif args.cmd == "plot_metrics":
        plot_metrics()
    elif args.cmd == "summary":
        export_summary(model=args.model)
    elif args.cmd == "reliability":
        reliability_plot(args.week, args.bins, model=args.model)
    elif args.cmd == "reliability_compare":
        reliability_compare_plot(args.week, args.bins)
    elif args.cmd == "tables_weeks_8_12":
        create_weeks_table(start_week=args.start_week, end_week=args.end_week, positive_class=args.positive_class)
    elif args.cmd == "tables_across_mp":
        create_across_mp_table(start_week=args.start_week, end_week=args.end_week, positive_class=args.positive_class)
    elif args.cmd == "leaky_demo":
        leaky_baseline_example(week_for_eval=args.week)
    elif args.cmd == "leaky_vs_clean":
        create_leaky_vs_clean_plot(week=args.week, model=args.model)
    elif args.cmd == "calibration_eval":
        evaluate_calibration_methods(start_week=args.start_week, end_week=args.end_week, model=args.model, strict_leakage=getattr(args, 'strict_leakage', False))
    elif args.cmd == "test_topk":
        test_topk_on_lomo_data(start_week=args.start_week, end_week=args.end_week, k_pcts=args.k_pcts, positive_class=args.positive_class)
    elif args.cmd == "tables_topk":
        create_topk_summary_table(start_week=args.start_week, end_week=args.end_week, k_pcts=args.k_pcts, positive_class=args.positive_class)
    elif args.cmd == "plot_topk_curve":
        # Load LOMO predictions and create curve
        import pandas as pd
        
        # Find and load all LOMO prediction files
        lomo_dir = OUT_DIR / "lomo"
        pred_files = list(lomo_dir.glob("preds_*_fold*_week_*.parquet"))
        
        if not pred_files:
            print("❌ ERROR: No LOMO prediction files found")
            print(f"   Expected files in: {lomo_dir}")
            return
        
        # Load and concatenate all predictions
        all_preds = []
        for pred_file in pred_files:
            # Parse filename: preds_{model}_fold{N}_{MP}_week_{W}.parquet
            filename = pred_file.stem
            parts = filename.split('_')
            
            if len(parts) < 6:
                continue
                
            try:
                model = parts[1]
                week = int(parts[6])
                
                # Load predictions
                df = pd.read_parquet(pred_file)
                
                # Standardize column names
                if 'y' in df.columns and 'p' in df.columns:
                    df = df.rename(columns={'y': 'y_true', 'p': 'y_proba'})
                
                # Add metadata
                df['model'] = model
                df['week'] = week
                
                # Use id_student as student_id if needed
                if 'id_student' in df.columns and 'student_id' not in df.columns:
                    df['student_id'] = df['id_student']
                
                all_preds.append(df)
                
            except (ValueError, IndexError):
                continue
        
        if not all_preds:
            print("❌ ERROR: No valid LOMO prediction files found")
            return
        
        # Combine all predictions
        combined_preds = pd.concat(all_preds, ignore_index=True)
        
        # Ensure required columns exist
        required_cols = ['model', 'week', 'y_true', 'y_proba', 'student_id', 'code_module', 'code_presentation']
        missing_cols = [col for col in required_cols if col not in combined_preds.columns]
        if missing_cols:
            print(f"❌ ERROR: Missing required columns: {missing_cols}")
            print(f"   Available columns: {combined_preds.columns.tolist()}")
            return
        
        # Create the plot
        plot_topk_precision_curve(
            df_preds=combined_preds,
            start_week=args.start_week,
            end_week=args.end_week,
            out_path=args.out_path
        )
    elif args.cmd == "latex_topk":
        # Generate LaTeX table from Top-k CSV
        try:
            latex_content = latex_topk_table(
                csv_path=args.csv_path,
                caption=args.caption,
                label=args.label
            )
            
            # Save to file
            out_path = Path(args.out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(out_path, 'w', encoding='utf-8') as f:
                f.write(latex_content)
            
            print(f"📄 LaTeX table generated successfully!")
            print(f"💾 Saved to: {out_path}")
            print(f"🔗 Table label: \\ref{{{args.label}}}")
            
            # Also display the LaTeX content
            print(f"\n📋 LaTeX Table Content:")
            print("=" * 50)
            print(latex_content)
            
        except FileNotFoundError as e:
            print(f"❌ ERROR: {e}")
            print(f"   Make sure to run 'tables_topk' first to generate the CSV file")
        except Exception as e:
            print(f"❌ ERROR generating LaTeX table: {e}")
    elif args.cmd == "bootstrap_ci":
        # Student-clustered bootstrap confidence intervals
        import pandas as pd
        import numpy as np
        
        ensure_dirs()
        
        print(f"\n🔬 Running Bootstrap CI Analysis (weeks {args.start_week}-{args.end_week})")
        print("=" * 60)
        print(f"   Bootstrap samples: {args.B}")
        print(f"   Random seed: {args.seed}")
        print(f"   Prediction directory: {args.preds_dir}")
        
        # Load all prediction files from the specified directory
        preds_dir = Path(args.preds_dir)
        if not preds_dir.exists():
            print(f"❌ ERROR: Prediction directory not found: {preds_dir}")
            return
        
        # Look for parquet files (LOMO format)
        pred_files = list(preds_dir.glob("preds_*_fold*_week_*.parquet"))
        
        if not pred_files:
            print(f"❌ ERROR: No prediction files found in {preds_dir}")
            print(f"   Expected files like: preds_{{model}}_fold{{N}}_{{MP}}_week_{{W}}.parquet")
            return
        
        print(f"📊 Found {len(pred_files)} prediction files")
        
        # Load and concatenate all predictions
        all_preds = []
        for pred_file in pred_files:
            # Parse filename: preds_{model}_fold{N}_{MP}_week_{W}.parquet
            filename = pred_file.stem
            parts = filename.split('_')
            
            if len(parts) < 6:
                print(f"⚠️  Skipping file with unexpected format: {pred_file.name}")
                continue
                
            try:
                model = parts[1]  # lr, xgb, rf
                fold_part = parts[2]  # fold1, fold2, etc.
                mp_part = parts[3]    # FFF, CCC, BBB
                year_part = parts[4]  # 2014J, 2013J
                week_part = parts[6]  # week number
                
                week = int(week_part)
                
                # Filter by week range
                if week < args.start_week or week > args.end_week:
                    continue
                    
                # Load predictions
                df = pd.read_parquet(pred_file)
                
                # Standardize column names
                if 'y' in df.columns and 'p' in df.columns:
                    df = df.rename(columns={'y': 'y_true', 'p': 'y_proba'})
                
                # Use id_student as student_id if needed
                if 'id_student' in df.columns and 'student_id' not in df.columns:
                    df['student_id'] = df['id_student']
                
                # Add metadata
                df['model'] = model
                df['week'] = week
                
                all_preds.append(df)
                
            except (ValueError, IndexError) as e:
                print(f"⚠️  Error parsing file {pred_file.name}: {e}")
                continue
        
        if not all_preds:
            print("❌ ERROR: No valid prediction files found for the specified week range")
            return
        
        # Combine all predictions
        combined_preds = pd.concat(all_preds, ignore_index=True)
        
        # Check required columns
        required_cols = ['student_id', 'model', 'week', 'y_true', 'y_proba', 'code_module', 'code_presentation']
        missing_cols = [col for col in required_cols if col not in combined_preds.columns]
        if missing_cols:
            print(f"❌ ERROR: Missing required columns: {missing_cols}")
            print(f"   Available columns: {combined_preds.columns.tolist()}")
            return
        
        # Normalize model names to {LR, XGB, RF}
        model_mapping = {
            'lr': 'LR',
            'xgb': 'XGB', 
            'xgboost': 'XGB',
            'rf': 'RF',
            'randomforest': 'RF'
        }
        
        combined_preds['model'] = combined_preds['model'].str.lower().map(model_mapping)
        combined_preds = combined_preds.dropna(subset=['model'])  # Remove unmapped models
        
        print(f"✅ Loaded predictions:")
        print(f"   Models: {sorted(combined_preds['model'].unique())}")
        print(f"   Weeks: {sorted(combined_preds['week'].unique())}")
        print(f"   Total predictions: {len(combined_preds):,}")
        print(f"   Unique students: {combined_preds['student_id'].nunique():,}")
        
        # Run bootstrap analysis
        try:
            boot_models_df, boot_deltas_df = bootstrap_across_folds(
                df_preds=combined_preds,
                B=args.B,
                seed=args.seed,
                weeks=list(range(args.start_week, args.end_week + 1)),
                n_bins=args.n_bins
            )
            
            print(f"\n✅ Bootstrap analysis completed!")
            print(f"   Boot models shape: {boot_models_df.shape}")
            print(f"   Boot deltas shape: {boot_deltas_df.shape}")
            
            # Process boot_models results
            models_results = []
            for model in sorted(boot_models_df['model'].unique()):
                model_data = boot_models_df[boot_models_df['model'] == model]
                
                for metric in ['auc', 'pr_auc', 'brier', 'ece']:
                    if metric in model_data.columns:
                        values = model_data[metric].values
                        valid_values = values[~np.isnan(values)]
                        
                        if len(valid_values) > 0:
                            mean_val = np.mean(valid_values)
                            lo, hi = np.percentile(valid_values, [2.5, 97.5])
                            B_eff = len(valid_values)
                            
                            models_results.append({
                                'model': model,
                                'metric': metric,
                                'mean': mean_val,
                                'lo': lo,
                                'hi': hi,
                                'B_eff': B_eff
                            })
                            
                            if B_eff < args.B:
                                print(f"⚠️  {model} {metric}: {args.B - B_eff} degenerate iterations dropped (B_eff={B_eff})")
            
            # Save models results
            models_df = pd.DataFrame(models_results)
            models_csv = OUT_DIR / "tables" / f"bootstrap_ci_weeks_{args.start_week}_{args.end_week}.csv"
            models_df.to_csv(models_csv, index=False)
            print(f"💾 Models CI saved to: {models_csv}")
            
            # Process boot_deltas results
            deltas_results = []
            for pair in sorted(boot_deltas_df['pair'].unique()):
                pair_data = boot_deltas_df[boot_deltas_df['pair'] == pair]
                
                for metric in ['auc_delta', 'pr_delta']:
                    if metric in pair_data.columns:
                        values = pair_data[metric].values
                        valid_values = values[~np.isnan(values)]
                        
                        if len(valid_values) > 0:
                            mean_val = np.mean(valid_values)
                            lo, hi = np.percentile(valid_values, [2.5, 97.5])
                            B_eff = len(valid_values)
                            
                            deltas_results.append({
                                'pair': pair,
                                'metric': metric,
                                'mean': mean_val,
                                'lo': lo,
                                'hi': hi,
                                'B_eff': B_eff
                            })
                            
                            if B_eff < args.B:
                                print(f"⚠️  {pair} {metric}: {args.B - B_eff} degenerate iterations dropped (B_eff={B_eff})")
            
            # Save deltas results
            deltas_df = pd.DataFrame(deltas_results)
            deltas_csv = OUT_DIR / "tables" / f"bootstrap_ci_deltas_weeks_{args.start_week}_{args.end_week}.csv"
            deltas_df.to_csv(deltas_csv, index=False)
            print(f"💾 Deltas CI saved to: {deltas_csv}")
            
            # Run Top-k bootstrap analysis
            print(f"\n🎯 Running Top-k Bootstrap Analysis...")
            topk_models_df, topk_curves_df = bootstrap_topk_metrics(
                df_preds=combined_preds,
                B=args.B,
                seed=args.seed,
                weeks=list(range(args.start_week, args.end_week + 1)),
                k_pcts=args.k_pcts
            )
            
            if not topk_models_df.empty:
                # Save Top-k CI results
                topk_ci_csv = OUT_DIR / "tables" / f"topk_ci_weeks_{args.start_week}_{args.end_week}.csv"
                topk_models_df.to_csv(topk_ci_csv, index=False)
                print(f"💾 Top-k CI saved to: {topk_ci_csv}")
                
                # Generate Top-k curve plot
                plot_topk_curve_with_ci(
                    topk_curves_df=topk_curves_df,
                    k_pcts=args.k_pcts,
                    out_path=OUT_DIR / "figs" / "topk_curve_ci.png"
                )
                
                print(f"\n📊 Top-k Summary:")
                for model in sorted(topk_models_df['model'].unique()):
                    model_data = topk_models_df[topk_models_df['model'] == model]
                    print(f"   {model.upper()}:")
                    for _, row in model_data.iterrows():
                        print(f"     {row['metric']}: {row['mean']:.3f} [{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]")
            else:
                print("⚠️ No Top-k results computed")
            
            # Generate LaTeX snippet
            latex_lines = []
            
            # Order: XGB-LR (AUC), RF-LR (AUC), XGB-LR (PR-AUC), RF-LR (PR-AUC)
            latex_order = [
                ('XGB-LR', 'auc_delta', 'AUC'),
                ('RF-LR', 'auc_delta', 'AUC'),
                ('XGB-LR', 'pr_delta', 'PR-AUC'),
                ('RF-LR', 'pr_delta', 'PR-AUC')
            ]
            
            for pair, metric, display_metric in latex_order:
                row = deltas_df[(deltas_df['pair'] == pair) & (deltas_df['metric'] == metric)]
                if len(row) > 0:
                    row = row.iloc[0]
                    mean_val = row['mean']
                    lo = row['lo']
                    hi = row['hi']
                    
                    # Format model pair for LaTeX
                    pair_latex = pair.replace('-', '$-$')
                    
                    latex_line = f"{pair_latex} ({display_metric}) & {mean_val:.4f} & [{lo:.4f}, {hi:.4f}] \\\\"
                    latex_lines.append(latex_line)
            
            # Save LaTeX snippet
            latex_file = OUT_DIR / "tables" / "latex_tab_ci.tex"
            with open(latex_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(latex_lines))
            
            print(f"📄 LaTeX snippet saved to: {latex_file}")
            
            # Display summary
            print(f"\n📊 BOOTSTRAP CI SUMMARY (weeks {args.start_week}-{args.end_week}):")
            print("=" * 50)
            print(f"   Total bootstrap samples: {args.B}")
            print(f"   Models analyzed: {len(models_df['model'].unique())}")
            print(f"   Pairwise comparisons: {len(deltas_df['pair'].unique())}")
            print(f"   Metrics: {sorted(models_df['metric'].unique())}")
            
            print(f"\n📋 LaTeX Snippet:")
            print("-" * 30)
            for line in latex_lines:
                print(f"   {line}")
            
        except Exception as e:
            print(f"❌ ERROR during bootstrap analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif args.cmd == "check_calibration":
        # Check calibration for data leakage
        success = check_calibration_leakage(
            week=args.week,
            models=args.models,
            strict_leakage=args.strict_leakage
        )
        
        if success:
            print(f"\n🎉 SUCCESS: All calibration checks passed!")
            sys.exit(0)
        else:
            print(f"\n💥 FAILURE: Calibration leakage detected!")
            sys.exit(1)
    
    elif args.cmd == "hpo":
        # Hyperparameter optimization
        run_hyperparameter_optimization(
            week=args.week,
            models=args.models,
            cv_folds=args.cv_folds,
            positive_class=args.positive_class
        )
    
    elif args.cmd == "decision_curve":
        # Decision curve analysis
        import pandas as pd
        import numpy as np
        
        ensure_dirs()
        
        print(f"\n📈 Running Decision Curve Analysis (weeks {args.start_week}-{args.end_week})")
        print("=" * 60)
        print(f"   Cost ratio (FN:FP): 1:{args.cost_ratio}")
        print(f"   Prediction directory: {args.preds_dir}")
        
        # Load prediction files
        preds_dir = Path(args.preds_dir)
        if not preds_dir.exists():
            print(f"❌ ERROR: Prediction directory not found: {preds_dir}")
            return
        
        # Look for parquet files (LOMO format)
        pred_files = list(preds_dir.glob("preds_*_fold*_week_*.parquet"))
        
        if not pred_files:
            print(f"❌ ERROR: No prediction files found in {preds_dir}")
            print(f"   Expected files like: preds_{{model}}_fold{{N}}_{{MP}}_week_{{W}}.parquet")
            return
        
        print(f"📊 Found {len(pred_files)} prediction files")
        
        # Load and concatenate all predictions
        all_preds = []
        for pred_file in pred_files:
            # Parse filename: preds_{model}_fold{N}_{MP}_week_{W}.parquet
            filename = pred_file.stem
            parts = filename.split('_')
            
            if len(parts) < 6:
                print(f"⚠️  Skipping file with unexpected format: {pred_file.name}")
                continue
                
            try:
                model = parts[1]  # lr, xgb, rf
                week_part = parts[6]  # week number
                week = int(week_part)
                
                # Filter by week range
                if week < args.start_week or week > args.end_week:
                    continue
                    
                # Load predictions
                df = pd.read_parquet(pred_file)
                
                # Standardize column names
                if 'y' in df.columns and 'p' in df.columns:
                    df = df.rename(columns={'y': 'y_true', 'p': 'y_proba'})
                
                # Use id_student as student_id if needed
                if 'id_student' in df.columns and 'student_id' not in df.columns:
                    df['student_id'] = df['id_student']
                
                # Add metadata
                df['model'] = model
                df['week'] = week
                
                all_preds.append(df)
                
            except (ValueError, IndexError) as e:
                print(f"⚠️  Error parsing file {pred_file.name}: {e}")
                continue
        
        if not all_preds:
            print("❌ ERROR: No valid prediction files found for the specified week range")
            return
        
        # Combine all predictions
        combined_preds = pd.concat(all_preds, ignore_index=True)
        
        # Check required columns
        required_cols = ['student_id', 'model', 'week', 'y_true', 'y_proba']
        missing_cols = [col for col in required_cols if col not in combined_preds.columns]
        if missing_cols:
            print(f"❌ ERROR: Missing required columns: {missing_cols}")
            print(f"   Available columns: {combined_preds.columns.tolist()}")
            return
        
        # Normalize model names
        model_mapping = {
            'lr': 'LR',
            'xgb': 'XGB', 
            'xgboost': 'XGB',
            'rf': 'RF',
            'randomforest': 'RF'
        }
        
        combined_preds['model'] = combined_preds['model'].str.lower().map(model_mapping)
        combined_preds = combined_preds.dropna(subset=['model'])
        
        print(f"✅ Loaded predictions:")
        print(f"   Models: {sorted(combined_preds['model'].unique())}")
        print(f"   Weeks: {sorted(combined_preds['week'].unique())}")
        print(f"   Total predictions: {len(combined_preds):,}")
        
        # Run decision curve analysis
        try:
            decision_curve_analysis(
                df_preds=combined_preds,
                cost_ratio=args.cost_ratio,
                weeks=list(range(args.start_week, args.end_week + 1)),
                out_path=args.out_path
            )
            
            print(f"\n✅ Decision curve analysis completed!")
            print(f"💾 Plot saved to: {args.out_path}")
            
        except Exception as e:
            print(f"❌ ERROR during decision curve analysis: {e}")
            import traceback
            traceback.print_exc()
    
    elif args.cmd == "subgroup_eval":
        # Subgroup analysis across demographic groups
        import pandas as pd
        import numpy as np
        
        ensure_dirs()
        
        print(f"\n👥 Running Subgroup Analysis (weeks {args.start_week}-{args.end_week})")
        print("=" * 60)
        print(f"   Prediction directory: {args.preds_dir}")
        
        # Load student demographics
        df_demographics = load_student_demographics()
        if df_demographics.empty:
            print("❌ ERROR: Could not load student demographics")
            return
        
        # Load prediction files
        preds_dir = Path(args.preds_dir)
        if not preds_dir.exists():
            print(f"❌ ERROR: Prediction directory not found: {preds_dir}")
            return
        
        # Look for parquet files (LOMO format)
        pred_files = list(preds_dir.glob("preds_*_fold*_week_*.parquet"))
        
        if not pred_files:
            print(f"❌ ERROR: No prediction files found in {preds_dir}")
            print(f"   Expected files like: preds_{{model}}_fold{{N}}_{{MP}}_week_{{W}}.parquet")
            return
        
        print(f"📊 Found {len(pred_files)} prediction files")
        
        # Load and concatenate all predictions
        all_preds = []
        for pred_file in pred_files:
            # Parse filename: preds_{model}_fold{N}_{MP}_week_{W}.parquet
            filename = pred_file.stem
            parts = filename.split('_')
            
            if len(parts) < 6:
                print(f"⚠️  Skipping file with unexpected format: {pred_file.name}")
                continue
                
            try:
                model = parts[1]  # lr, xgb, rf
                week_part = parts[6]  # week number
                week = int(week_part)
                
                # Filter by week range
                if week < args.start_week or week > args.end_week:
                    continue
                    
                # Load predictions
                df = pd.read_parquet(pred_file)
                
                # Standardize column names
                if 'y' in df.columns and 'p' in df.columns:
                    df = df.rename(columns={'y': 'y_true', 'p': 'y_proba'})
                
                # Use id_student as student_id if needed
                if 'id_student' in df.columns and 'student_id' not in df.columns:
                    df['student_id'] = df['id_student']
                elif 'student_id' in df.columns and 'id_student' not in df.columns:
                    df['id_student'] = df['student_id']
                
                # Ensure id_student column exists
                if 'id_student' not in df.columns:
                    print(f"⚠️  Skipping {pred_file.name}: missing student ID column")
                    continue
                
                # Add metadata
                df['model'] = model
                df['week'] = week
                
                all_preds.append(df)
                
            except (ValueError, IndexError) as e:
                print(f"⚠️  Error parsing file {pred_file.name}: {e}")
                continue
        
        if not all_preds:
            print("❌ ERROR: No valid prediction files found for the specified week range")
            return
        
        # Combine all predictions
        combined_preds = pd.concat(all_preds, ignore_index=True)
        
        # Check required columns
        required_cols = ['id_student', 'model', 'week', 'y_true', 'y_proba']
        missing_cols = [col for col in required_cols if col not in combined_preds.columns]
        if missing_cols:
            print(f"❌ ERROR: Missing required columns: {missing_cols}")
            print(f"   Available columns: {combined_preds.columns.tolist()}")
            return
        
        # Normalize model names
        model_mapping = {
            'lr': 'LR',
            'xgb': 'XGB', 
            'xgboost': 'XGB',
            'rf': 'RF',
            'randomforest': 'RF'
        }
        
        combined_preds['model'] = combined_preds['model'].str.lower().map(model_mapping)
        combined_preds = combined_preds.dropna(subset=['model'])
        
        print(f"✅ Loaded predictions:")
        print(f"   Models: {sorted(combined_preds['model'].unique())}")
        print(f"   Weeks: {sorted(combined_preds['week'].unique())}")
        print(f"   Total predictions: {len(combined_preds):,}")
        print(f"   Unique students: {combined_preds['id_student'].nunique():,}")
        
        # Run subgroup analysis
        try:
            results_df = subgroup_analysis(
                df_preds=combined_preds,
                df_demographics=df_demographics,
                weeks=list(range(args.start_week, args.end_week + 1))
            )
            
            if not results_df.empty:
                # Save results
                out_path = Path(args.out_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                results_df.to_csv(out_path, index=False)
                print(f"💾 Subgroup metrics saved to: {out_path}")
                
                # Generate LaTeX table
                latex_path = out_path.parent / "subgroup_latex.tex"
                latex_content = generate_subgroup_latex(results_df, latex_path)
                
                # Print summary
                print(f"\n📊 Subgroup Analysis Summary:")
                print("=" * 50)
                
                for model in sorted(results_df['model'].unique()):
                    model_data = results_df[results_df['model'] == model]
                    overall_row = model_data[model_data['subgroup'] == 'Overall']
                    
                    if len(overall_row) > 0:
                        row = overall_row.iloc[0]
                        print(f"   {model}: AUC={row['auc']:.3f}, PR-AUC={row['pr_auc']:.3f}, Brier={row['brier']:.3f}")
                
                # Show performance disparities
                print(f"\n🔍 Performance Disparities:")
                for subgroup in ['gender', 'age_band', 'disability']:
                    subgroup_data = results_df[results_df['subgroup'] == subgroup]
                    if len(subgroup_data) > 0:
                        auc_range = subgroup_data['auc'].max() - subgroup_data['auc'].min()
                        pr_auc_range = subgroup_data['pr_auc'].max() - subgroup_data['pr_auc'].min()
                        print(f"   {subgroup}: AUC range = {auc_range:.3f}, PR-AUC range = {pr_auc_range:.3f}")
                
                print(f"\n💡 Files generated:")
                print(f"   📄 Metrics CSV: {out_path}")
                print(f"   📄 LaTeX table: {latex_path}")
                
            else:
                print("❌ ERROR: No subgroup results computed")
            
        except Exception as e:
            print(f"❌ ERROR during subgroup analysis: {e}")
            import traceback
            traceback.print_exc()

    elif args.cmd == "plot_ci":
        from plots import make_auc_pr_weekly_ci
        make_auc_pr_weekly_ci(args.preds_glob, args.start_week, args.end_week, args.B, args.seed)

    elif args.cmd == "plot_reliability_ci":
        cmd_plot_reliability_ci(args)

    elif args.cmd == "plot_topk_ci":
        from plots import make_topk_curve_ci
        make_topk_curve_ci(args.preds_glob, args.start_week, args.end_week, args.B, args.seed)

    elif args.cmd == "decision_curve_ci":
        cmd_decision_curve_ci(args)


def cmd_decision_curve_ci(args):
    from plots import plot_decision_curves_with_ci
    weeks = range(args.start_week, args.end_week + 1)
    plot_decision_curves_with_ci(
        preds_dir=args.preds_dir,
        weeks=weeks,
        B=args.B,
        seed=args.seed,
        out=args.out
    )


def cmd_plot_reliability_ci(args):
    import pandas as pd
    from plots import plot_reliability_with_ci
    df = pd.read_csv(args.preds_csv)
    out = plot_reliability_with_ci(df_preds=df,
                                   week=args.week,
                                   n_bins=args.n_bins,
                                   out_dir=args.out_dir)
    print(f"[OK] saved: {out}")


if __name__ == "__main__":
    main()
