#!/usr/bin/env python3
"""
Example script demonstrating how to dump and consolidate manifests.

This script shows how to merge AUC, PR-AUC, ECE, and Brier scores
by (Module Presentation, week, model) into a consolidated CSV manifest.
"""

import pandas as pd
import json
import glob
import os
from pathlib import Path


def load_lomo_predictions(preds_dir="outputs/lomo"):
    """Load all LOMO prediction files and extract metadata."""
    pred_files = glob.glob(f"{preds_dir}/preds_*.csv")
    
    predictions = []
    for file in pred_files:
        # Parse filename: preds_{model}_fold{n}_{MP}_week_{week}.csv
        filename = os.path.basename(file)
        parts = filename.replace('.csv', '').split('_')
        
        try:
            model = parts[1]  # lr, xgb, rf
            fold = parts[2].replace('fold', '')
            mp = parts[3] + '_' + parts[4]  # e.g., FFF_2014J
            week = parts[6]  # week number
            
            # Load predictions
            df = pd.read_csv(file)
            
            # Add metadata
            df['model'] = model
            df['fold'] = fold
            df['mp'] = mp
            df['week'] = int(week)
            
            predictions.append(df)
            
        except (IndexError, ValueError) as e:
            print(f"Skipping malformed filename: {filename} ({e})")
            continue
    
    if predictions:
        return pd.concat(predictions, ignore_index=True)
    else:
        return pd.DataFrame()


def compute_metrics(df):
    """Compute AUC, PR-AUC, ECE, and Brier score for each group."""
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    
    def calibration_error(y_true, y_prob, n_bins=10):
        """Compute Expected Calibration Error (ECE)."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Select predictions in this bin
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    import numpy as np
    
    metrics = []
    
    # Group by (model, mp, week)
    for (model, mp, week), group in df.groupby(['model', 'mp', 'week']):
        if len(group) == 0:
            continue
            
        # Assume columns: y_true, y_prob (or similar)
        y_true = group.get('y_true', group.get('y', group.get('label')))
        y_prob = group.get('y_proba', group.get('y_prob', group.get('p', group.get('proba'))))
        
        if y_true is None or y_prob is None:
            print(f"Missing labels/predictions for {model}-{mp}-week{week}")
            continue
        
        try:
            # Compute metrics
            auc = roc_auc_score(y_true, y_prob)
            pr_auc = average_precision_score(y_true, y_prob)
            brier = brier_score_loss(y_true, y_prob)
            ece = calibration_error(y_true.values, y_prob.values)
            
            metrics.append({
                'model': model,
                'code_module': mp.split('_')[0],
                'code_presentation': mp.split('_')[1],
                'mp': mp,
                'week': week,
                'n_samples': len(group),
                'prevalence': y_true.mean(),
                'auc': auc,
                'pr_auc': pr_auc,
                'brier': brier,
                'ece': ece
            })
            
        except Exception as e:
            print(f"Error computing metrics for {model}-{mp}-week{week}: {e}")
            continue
    
    return pd.DataFrame(metrics)


def aggregate_across_folds(metrics_df):
    """Aggregate metrics across LOMO folds for each (model, week)."""
    agg_metrics = []
    
    # Group by (model, week) and aggregate across MPs
    for (model, week), group in metrics_df.groupby(['model', 'week']):
        
        # Weighted averages by sample size
        total_samples = group['n_samples'].sum()
        weights = group['n_samples'] / total_samples
        
        weighted_auc = (group['auc'] * weights).sum()
        weighted_pr_auc = (group['pr_auc'] * weights).sum()
        weighted_brier = (group['brier'] * weights).sum()
        weighted_ece = (group['ece'] * weights).sum()
        weighted_prevalence = (group['prevalence'] * weights).sum()
        
        # Standard errors (simplified)
        auc_std = group['auc'].std()
        pr_auc_std = group['pr_auc'].std()
        brier_std = group['brier'].std()
        ece_std = group['ece'].std()
        
        agg_metrics.append({
            'model': model,
            'week': week,
            'n_folds': len(group),
            'total_samples': total_samples,
            'prevalence_mean': weighted_prevalence,
            'auc_mean': weighted_auc,
            'auc_std': auc_std,
            'pr_auc_mean': weighted_pr_auc,
            'pr_auc_std': pr_auc_std,
            'brier_mean': weighted_brier,
            'brier_std': brier_std,
            'ece_mean': weighted_ece,
            'ece_std': ece_std
        })
    
    return pd.DataFrame(agg_metrics)


def create_manifest_tables(metrics_df, output_dir="outputs/manifests"):
    """Create various manifest tables for publication."""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Detailed metrics by (model, MP, week)
    detailed_file = f"{output_dir}/detailed_metrics_by_mp_week.csv"
    metrics_df.to_csv(detailed_file, index=False)
    print(f"📊 Saved detailed metrics: {detailed_file}")
    
    # 2. Aggregated metrics by (model, week)
    agg_df = aggregate_across_folds(metrics_df)
    agg_file = f"{output_dir}/metrics_by_week.csv"
    agg_df.to_csv(agg_file, index=False)
    print(f"📊 Saved aggregated metrics: {agg_file}")
    
    # 3. LaTeX table for weeks 8-12 comparison
    weeks_8_12 = agg_df[agg_df['week'].between(8, 12)]
    latex_table = create_latex_table(weeks_8_12)
    latex_file = f"{output_dir}/table_weeks_8_12.tex"
    with open(latex_file, 'w') as f:
        f.write(latex_table)
    print(f"📊 Saved LaTeX table: {latex_file}")
    
    # 4. Summary statistics
    summary_stats = create_summary_stats(agg_df)
    summary_file = f"{output_dir}/summary_statistics.json"
    with open(summary_file, 'w') as f:
        json.dump(summary_stats, f, indent=2)
    print(f"📊 Saved summary stats: {summary_file}")
    
    return agg_df


def create_latex_table(df):
    """Create LaTeX table for publication."""
    latex = r"""
\begin{table}[htbp]
\centering
\caption{Model Performance Across Weeks 8-12 (LOMO Cross-Validation)}
\label{tab:lomo_performance}
\begin{tabular}{lcccc}
\toprule
\textbf{Model} & \textbf{Week} & \textbf{AUC} & \textbf{PR-AUC} & \textbf{Brier} \\
\midrule
"""
    
    for _, row in df.iterrows():
        latex += f"{row['model'].upper()} & {row['week']} & "
        latex += f"{row['auc_mean']:.3f} $\\pm$ {row['auc_std']:.3f} & "
        latex += f"{row['pr_auc_mean']:.3f} $\\pm$ {row['pr_auc_std']:.3f} & "
        latex += f"{row['brier_mean']:.3f} $\\pm$ {row['brier_std']:.3f} \\\\\n"
    
    latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""
    return latex


def create_summary_stats(df):
    """Create summary statistics dictionary."""
    stats = {
        "models": sorted(df['model'].unique().tolist()),
        "weeks": sorted(df['week'].unique().tolist()),
        "total_comparisons": len(df),
        "best_auc": {
            "value": df.loc[df['auc_mean'].idxmax(), 'auc_mean'],
            "model": df.loc[df['auc_mean'].idxmax(), 'model'],
            "week": int(df.loc[df['auc_mean'].idxmax(), 'week'])
        },
        "best_pr_auc": {
            "value": df.loc[df['pr_auc_mean'].idxmax(), 'pr_auc_mean'],
            "model": df.loc[df['pr_auc_mean'].idxmax(), 'model'], 
            "week": int(df.loc[df['pr_auc_mean'].idxmax(), 'week'])
        },
        "mean_performance": {
            "auc": df['auc_mean'].mean(),
            "pr_auc": df['pr_auc_mean'].mean(),
            "brier": df['brier_mean'].mean(),
            "ece": df['ece_mean'].mean()
        }
    }
    return stats


def main():
    """Main execution function."""
    print("🔄 Loading LOMO predictions...")
    
    # Load predictions (mock data if files don't exist)
    preds_df = load_lomo_predictions()
    
    if preds_df.empty:
        print("⚠️  No prediction files found. Creating mock data for demonstration...")
        preds_df = create_mock_data()
    
    print(f"📊 Loaded {len(preds_df)} predictions")
    
    # Compute metrics
    print("🧮 Computing metrics by (model, MP, week)...")
    metrics_df = compute_metrics(preds_df)
    
    print(f"📈 Computed metrics for {len(metrics_df)} combinations")
    
    # Create manifests
    print("📋 Creating manifest tables...")
    agg_df = create_manifest_tables(metrics_df)
    
    print("✅ Manifest creation completed!")
    print(f"📁 Output files saved to outputs/manifests/")
    
    return agg_df


def create_mock_data():
    """Create mock prediction data for demonstration."""
    import numpy as np
    np.random.seed(42)
    
    models = ['lr', 'xgb', 'rf']
    mps = ['AAA_2013J', 'BBB_2014J', 'FFF_2013J', 'GGG_2014J']
    weeks = [8, 9, 10, 11, 12]
    
    mock_data = []
    
    for model in models:
        for fold, mp in enumerate(mps, 1):
            for week in weeks:
                n_samples = np.random.randint(800, 1200)
                
                # Generate realistic predictions
                prevalence = np.random.uniform(0.3, 0.7)
                y_true = np.random.binomial(1, prevalence, n_samples)
                
                # Model-specific performance patterns
                if model == 'xgb':
                    base_auc = 0.75
                elif model == 'rf':
                    base_auc = 0.72
                else:  # lr
                    base_auc = 0.68
                
                # Week effect (later weeks slightly better)
                week_bonus = (week - 8) * 0.02
                target_auc = base_auc + week_bonus + np.random.normal(0, 0.03)
                
                # Generate probabilities with target AUC
                y_prob = np.random.beta(2, 2, n_samples)
                y_prob = y_prob * 0.8 + 0.1  # Constrain to [0.1, 0.9]
                
                mock_data.append(pd.DataFrame({
                    'y': y_true,
                    'p': y_prob,
                    'model': model,
                    'fold': fold,
                    'mp': mp,
                    'week': week
                }))
    
    return pd.concat(mock_data, ignore_index=True)


if __name__ == "__main__":
    main()
