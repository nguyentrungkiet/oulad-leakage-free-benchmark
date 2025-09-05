import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

def plot_bootstrap_violin(boot_models, metric="auc", out="outputs/figs/boot_violin_auc.png"):
    """
    boot_models: DataFrame ['iter','model','auc','pr_auc','brier','ece'].
    Create a single matplotlib figure (no subplots). One violin per model.
    """
    df = boot_models.copy()
    models = sorted(df["model"].unique())
    data = [df[df["model"]==m][metric].dropna().to_numpy() for m in models]
    fig, ax = plt.subplots()
    ax.violinplot(data, showmeans=True, showextrema=False)
    ax.set_xticks(range(1, len(models)+1), models)
    ax.set_ylabel(metric)
    fig.tight_layout()
    fig.savefig(out, dpi=200)

def plot_bootstrap_ci_bars(boot_ci_df, metric_name="auc", out="outputs/figs/boot_ci_bars.png"):
    """
    Plot confidence interval bar chart from aggregated bootstrap CI data.
    boot_ci_df: DataFrame with columns ['model', 'metric', 'mean', 'lo', 'hi']
    """
    df = boot_ci_df[boot_ci_df['metric'] == metric_name].copy()
    models = df['model'].tolist()
    means = df['mean'].tolist()
    lows = df['lo'].tolist() 
    highs = df['hi'].tolist()
    
    # Calculate error bars
    yerr_low = [m - l for m, l in zip(means, lows)]
    yerr_high = [h - m for h, m in zip(highs, means)]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    x_pos = np.arange(len(models))
    
    bars = ax.bar(x_pos, means, yerr=[yerr_low, yerr_high], 
                  capsize=10, alpha=0.7, color=['#1f77b4', '#ff7f0e', '#2ca02c'][:len(models)])
    
    ax.set_xlabel('Model')
    ax.set_ylabel(f'{metric_name.upper()} (95% CI)')
    ax.set_title(f'Bootstrap Confidence Intervals - {metric_name.upper()}')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models)
    ax.grid(True, alpha=0.3)
    
    # Add value labels
    for i, (bar, mean, low, high) in enumerate(zip(bars, means, lows, highs)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + yerr_high[i] + 0.001,
                f'{mean:.3f}\n[{low:.3f}, {high:.3f}]', 
                ha='center', va='bottom', fontsize=9)
    
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close()

def plot_bootstrap_delta_hist(boot_deltas, metric="auc_delta", out="outputs/figs/boot_delta_auc.png"):
    """
    Histogram of pairwise delta distribution (e.g., XGB-LR AUC).
    """
    df = boot_deltas.copy()
    fig, ax = plt.subplots()
    for pair, sub in df.groupby("pair"):
        ax.hist(sub[metric].dropna(), bins=40, alpha=0.5, label=pair)
    ax.legend()
    ax.set_xlabel(metric)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out, dpi=200)

def plot_bootstrap_delta_bars(boot_deltas_df, out="outputs/figs/boot_delta_bars.png"):
    """
    Plot model comparison deltas with confidence intervals.
    boot_deltas_df: DataFrame with columns ['pair', 'metric', 'mean', 'lo', 'hi']
    """
    # Filter for main metrics
    metrics_to_plot = ['auc_delta', 'pr_delta']
    df = boot_deltas_df[boot_deltas_df['metric'].isin(metrics_to_plot)].copy()
    
    pairs = df['pair'].unique()
    n_pairs = len(pairs)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        metric_data = df[df['metric'] == metric]
        
        pairs_list = metric_data['pair'].tolist()
        means = metric_data['mean'].tolist()
        lows = metric_data['lo'].tolist()
        highs = metric_data['hi'].tolist()
        
        # Calculate error bars
        yerr_low = [m - l for m, l in zip(means, lows)]
        yerr_high = [h - m for h, m in zip(highs, means)]
        
        x_pos = np.arange(len(pairs_list))
        colors = ['#ff7f0e', '#2ca02c'][:len(pairs_list)]
        
        bars = ax.bar(x_pos, means, yerr=[yerr_low, yerr_high], 
                      capsize=10, alpha=0.7, color=colors)
        
        # Add horizontal line at 0
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        ax.set_xlabel('Model Comparison')
        metric_label = 'AUC' if 'auc' in metric else 'PR-AUC'
        ax.set_ylabel(f'{metric_label} Difference (95% CI)')
        ax.set_title(f'{metric_label} Model Differences')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(pairs_list)
        ax.grid(True, alpha=0.3)
        
        # Add value labels and significance markers
        for j, (bar, mean, low, high) in enumerate(zip(bars, means, lows, highs)):
            # Check if CI excludes 0 (significant)
            significant = not (low <= 0 <= high)
            sig_marker = "***" if significant else "n.s."
            
            ax.text(bar.get_x() + bar.get_width()/2, 
                   bar.get_height() + yerr_high[j] + 0.002,
                   f'{mean:.4f}\n[{low:.4f}, {high:.4f}]\n{sig_marker}', 
                   ha='center', va='bottom', fontsize=8,
                   weight='bold' if significant else 'normal')
    
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close()


# Weekly confidence interval utilities
import pandas as pd


def _bootstrap_students_once(df, rng):
    # sample students with replacement, keep all rows of sampled students
    sids = df['student_id'].unique()
    boot = rng.choice(sids, size=len(sids), replace=True)
    return df[df['student_id'].isin(boot)]


def _safe_auc(y, p):
    from sklearn.metrics import roc_auc_score
    try:
        if len(np.unique(y)) < 2: return np.nan
        return roc_auc_score(y, p)
    except Exception:
        return np.nan


def _safe_prauc(y, p):
    from sklearn.metrics import average_precision_score
    try:
        if len(np.unique(y)) < 2: return np.nan
        return average_precision_score(y, p)
    except Exception:
        return np.nan


def weekly_metric_ci(df, metric="auc", weeks=range(2,13), B=2000, seed=42):
    """
    df columns: student_id, model, week, y_true, y_proba, code_module, code_presentation
    Returns DataFrame: week, model, mean, lo, hi
    CI: percentile 2.5/97.5 over student-clustered bootstrap per week.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for m in sorted(df['model'].unique()):
        d_m = df[df['model']==m]
        for w in weeks:
            d_mw = d_m[d_m['week']==w]
            if d_mw.empty:
                rows.append(dict(week=w, model=m, mean=np.nan, lo=np.nan, hi=np.nan))
                continue
            vals = []
            for b in range(B):
                db = _bootstrap_students_once(d_mw, rng)
                y = db['y_true'].values
                p = db['y_proba'].values
                v = _safe_auc(y,p) if metric=="auc" else _safe_prauc(y,p)
                vals.append(v)
            a = np.array(vals, dtype=float)
            a = a[~np.isnan(a)]
            if a.size==0:
                rows.append(dict(week=w, model=m, mean=np.nan, lo=np.nan, hi=np.nan))
            else:
                rows.append(dict(week=w, model=m,
                                mean=float(np.nanmean(a)),
                                lo=float(np.nanpercentile(a,2.5)),
                                hi=float(np.nanpercentile(a,97.5))))
    return pd.DataFrame(rows)


def plot_weekly_ci(df_ci, title, ylabel, out_png):
    """
    df_ci: columns week, model, mean, lo, hi
    Saves a single matplotlib figure with lines + fill_between per model
    """
    plt.figure(figsize=(6.8,3.6), dpi=300)
    for m in sorted(df_ci['model'].unique()):
        d = df_ci[df_ci['model']==m].sort_values('week')
        plt.plot(d['week'], d['mean'], label=m)
        plt.fill_between(d['week'], d['lo'], d['hi'], alpha=0.25)
    plt.xlabel("Week")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def make_auc_pr_weekly_ci(preds_csv_glob: str,
                          start_week=2, end_week=12,
                          B=2000, seed=42,
                          out_auc="outputs/figs/auc_by_week_compare_ci.png",
                          out_pr="outputs/figs/pr_by_week_compare_ci.png",
                          out_auc_csv="outputs/tables/auc_by_week_ci.csv",
                          out_pr_csv="outputs/tables/pr_by_week_ci.csv"):
    """
    Load all test prediction CSVs (glob), concat, filter weeks, compute weekly AUC/PR with CI, and plot both figures.
    Now supports both CSV and parquet files with different column naming conventions.
    Expected columns after processing: student_id, model, week, y_true, y_proba, code_module, code_presentation
    """
    import glob
    import os
    import re
    
    paths = sorted(glob.glob(preds_csv_glob))
    if not paths: raise FileNotFoundError(f"No predictions found: {preds_csv_glob}")
    
    dfs = []
    for path in paths:
        filename = os.path.basename(path)
        
        # Load file (CSV or parquet)
        if path.endswith('.parquet'):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        
        # Extract model and week from filename
        # Expected format: preds_{model}_fold{N}_{MP}_week_{W}.{ext}
        match = re.search(r'preds_(\w+)_fold\d+_(.+)_week_(\d+)', filename)
        if match:
            model = match.group(1).upper()  # LR, XGB, RF
            week = int(match.group(3))      # Week number
        else:
            print(f"Warning: Could not parse model/week from {filename}")
            continue
            
        # Filter by week range
        if week < start_week or week > end_week:
            continue
        
        # Standardize column names
        if 'id_student' in df.columns and 'student_id' not in df.columns:
            df['student_id'] = df['id_student']
        if 'y' in df.columns and 'y_true' not in df.columns:
            df['y_true'] = df['y']
        if 'p' in df.columns and 'y_proba' not in df.columns:
            df['y_proba'] = df['p']
            
        # Add metadata
        df['model'] = model
        df['week'] = week
        
        # Ensure required columns exist
        required_cols = ['student_id', 'y_true', 'y_proba', 'model', 'week']
        if all(col in df.columns for col in required_cols):
            dfs.append(df[required_cols + [col for col in ['code_module', 'code_presentation'] if col in df.columns]])
        else:
            print(f"Warning: Missing required columns in {filename}")
    
    if not dfs:
        raise ValueError("No valid prediction files found for the specified week range")
    
    df = pd.concat(dfs, ignore_index=True)
    df = df[(df['week']>=start_week)&(df['week']<=end_week)]
    weeks = list(range(start_week, end_week+1))

    auc_ci = weekly_metric_ci(df, metric="auc", weeks=weeks, B=B, seed=seed)
    pr_ci  = weekly_metric_ci(df, metric="pr",  weeks=weeks, B=B, seed=seed)

    # persist tables
    os.makedirs("outputs/figs", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)
    auc_ci.to_csv(out_auc_csv, index=False)
    pr_ci.to_csv(out_pr_csv, index=False)

    # plots
    plot_weekly_ci(auc_ci, "AUC by Week with 95% CI (Across MPs)", "AUC", out_auc)
    plot_weekly_ci(pr_ci,  "PR-AUC by Week with 95% CI (Across MPs)", "PR-AUC", out_pr)


# Reliability plotting with confidence intervals
def _ece_bins_stats(y_true, y_prob, n_bins=10):
    # equal-width bins in [0,1]
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    idx = np.digitize(y_prob, bins) - 1
    centers = 0.5*(bins[:-1]+bins[1:])
    acc = np.full(n_bins, np.nan)
    conf = np.full(n_bins, np.nan)
    for k in range(n_bins):
        mask = (idx==k)
        if mask.sum()==0: continue
        conf[k] = float(np.mean(y_prob[mask]))
        acc[k]  = float(np.mean(y_true[mask]))
    return centers, conf, acc


def reliability_week_ci(df, week=8, n_bins=10, B=2000, seed=42):
    """
    df cols: student_id, model, week, y_true, y_proba, ...
    Returns long DataFrame with columns: model, bin, center, conf_mean, conf_lo, conf_hi, acc_mean, acc_lo, acc_hi
    """
    rng = np.random.default_rng(seed)
    out = []
    for m in sorted(df['model'].unique()):
        d_m = df[(df['model']==m)&(df['week']==week)]
        if d_m.empty: continue
        conf_list, acc_list = [], []
        centers_ref = None
        for b in range(B):
            db = _bootstrap_students_once(d_m, rng)
            cts, conf, acc = _ece_bins_stats(db['y_true'].values, db['y_proba'].values, n_bins=n_bins)
            if centers_ref is None: centers_ref = cts
            conf_list.append(conf)
            acc_list.append(acc)
        conf_arr = np.vstack(conf_list)  # shape B x n_bins
        acc_arr  = np.vstack(acc_list)
        for i, ctr in enumerate(centers_ref):
            conf_col = conf_arr[:,i]
            acc_col  = acc_arr[:,i]
            conf_col = conf_col[~np.isnan(conf_col)]
            acc_col  = acc_col[~np.isnan(acc_col)]
            out.append(dict(
                model=m, bin=i, center=float(ctr),
                conf_mean=float(np.nanmean(conf_col)) if conf_col.size else np.nan,
                conf_lo=float(np.nanpercentile(conf_col,2.5)) if conf_col.size else np.nan,
                conf_hi=float(np.nanpercentile(conf_col,97.5)) if conf_col.size else np.nan,
                acc_mean=float(np.nanmean(acc_col)) if acc_col.size else np.nan,
                acc_lo=float(np.nanpercentile(acc_col,2.5)) if acc_col.size else np.nan,
                acc_hi=float(np.nanpercentile(acc_col,97.5)) if acc_col.size else np.nan
            ))
    return pd.DataFrame(out)


def plot_reliability_week_ci(df_rel, week=8, out_png="outputs/figs/reliability_week_8_compare_ci.png"):
    plt.figure(figsize=(6.8,3.6), dpi=300)
    # identity
    xs = np.linspace(0,1,200)
    plt.plot(xs, xs, linestyle="--", linewidth=1)
    for m in sorted(df_rel['model'].unique()):
        d = df_rel[df_rel['model']==m].sort_values('center')
        plt.plot(d['center'], d['acc_mean'], label=m)
        plt.fill_between(d['center'], d['acc_lo'], d['acc_hi'], alpha=0.25)
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed fraction (positives)")
    plt.title(f"Reliability (Week {week}) with 95% CI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def make_reliability_ci(preds_glob="outputs/lomo/*.parquet", week=8, n_bins=10, B=2000, seed=42,
                        out_csv="outputs/tables/reliability_week8_ci.csv",
                        out_png="outputs/figs/reliability_week_8_compare_ci.png"):
    import glob, os, re
    
    paths = sorted(glob.glob(preds_glob))
    if not paths: raise FileNotFoundError(preds_glob)
    
    dfs = []
    for path in paths:
        filename = os.path.basename(path)
        
        # Load file (CSV or parquet)
        if path.endswith('.parquet'):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        
        # Extract model and week from filename
        # Expected format: preds_{model}_fold{N}_{MP}_week_{W}.{ext}
        match = re.search(r'preds_(\w+)_fold\d+_(.+)_week_(\d+)', filename)
        if match:
            model = match.group(1).lower()  # lr, xgb, rf (keep lowercase)
            file_week = int(match.group(3))      # Week number
        else:
            print(f"Warning: Could not parse model/week from {filename}")
            continue
            
        # Filter by week
        if file_week != week:
            continue
        
        # Standardize column names
        if 'id_student' in df.columns and 'student_id' not in df.columns:
            df['student_id'] = df['id_student']
        if 'y' in df.columns and 'y_true' not in df.columns:
            df['y_true'] = df['y']
        if 'p' in df.columns and 'y_proba' not in df.columns:
            df['y_proba'] = df['p']
            
        # Add metadata
        df['model'] = model
        df['week'] = file_week
        
        # Ensure required columns exist
        required_cols = ['student_id', 'y_true', 'y_proba', 'model', 'week']
        if all(col in df.columns for col in required_cols):
            dfs.append(df[required_cols])
        else:
            print(f"Warning: Missing required columns in {filename}")
    
    if not dfs:
        raise ValueError(f"No valid prediction files found for week {week}")
    
    df = pd.concat(dfs, ignore_index=True)
    
    os.makedirs("outputs/figs", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)
    rel = reliability_week_ci(df, week=week, n_bins=n_bins, B=B, seed=seed)
    rel.to_csv(out_csv, index=False)
    plot_reliability_week_ci(rel, week=week, out_png=out_png)
    return rel


# Top-k precision curve with confidence intervals
def _precision_at_k(y, score, k_pct):
    n = len(y)
    k = max(1, int(np.floor(k_pct/100.0 * n)))
    if k<=0: return np.nan
    order = np.argsort(-score)
    top = y[order][:k]
    return float(np.mean(top))


def topk_curve_ci(df, weeks=range(8,13), k_grid=(1,2,5,10,15,20,25,30), B=2000, seed=42):
    """
    df cols: student_id, model, week, y_true, y_proba, ...
    Returns DataFrame: model, k_pct, mean, lo, hi
    Macro-average P@k across weeks per bootstrap replicate.
    """
    rng = np.random.default_rng(seed)
    out = []
    for m in sorted(df['model'].unique()):
        d_m = df[df['model']==m]
        d_m = d_m[d_m['week'].isin(weeks)]
        if d_m.empty: continue
        # group by week for efficiency
        byw = {w: d for w, d in d_m.groupby('week')}
        for k_pct in k_grid:
            vals = []
            for b in range(B):
                wk_vals = []
                for w, dw in byw.items():
                    db = _bootstrap_students_once(dw, rng)
                    y = db['y_true'].to_numpy()
                    p = db['y_proba'].to_numpy()
                    v = _precision_at_k(y, p, k_pct)
                    if not np.isnan(v): wk_vals.append(v)
                if len(wk_vals):
                    vals.append(float(np.mean(wk_vals)))
            a = np.array(vals, dtype=float)
            a = a[~np.isnan(a)]
            if a.size:
                out.append(dict(model=m, k_pct=float(k_pct),
                                mean=float(np.nanmean(a)),
                                lo=float(np.nanpercentile(a,2.5)),
                                hi=float(np.nanpercentile(a,97.5))))
    return pd.DataFrame(out)


def plot_topk_ci(df_ci, out_png="outputs/figs/topk_curve_ci.png"):
    plt.figure(figsize=(6.8,3.6), dpi=300)
    for m in sorted(df_ci['model'].unique()):
        d = df_ci[df_ci['model']==m].sort_values('k_pct')
        plt.plot(d['k_pct'], d['mean'], label=m)
        plt.fill_between(d['k_pct'], d['lo'], d['hi'], alpha=0.25)
    plt.xlabel("Budget k (%)")
    plt.ylabel("Precision@k")
    plt.title("Top-k Precision (Weeks 8–12) with 95% CI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def make_topk_curve_ci(preds_glob="outputs/lomo/*.parquet", start_week=8, end_week=12,
                       B=2000, seed=42,
                       out_csv="outputs/tables/topk_curve_ci.csv",
                       out_png="outputs/figs/topk_curve_ci.png"):
    import glob, os, re
    
    paths = sorted(glob.glob(preds_glob))
    if not paths: raise FileNotFoundError(preds_glob)
    
    dfs = []
    for path in paths:
        filename = os.path.basename(path)
        
        # Load file (CSV or parquet)
        if path.endswith('.parquet'):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        
        # Extract model and week from filename
        # Expected format: preds_{model}_fold{N}_{MP}_week_{W}.{ext}
        match = re.search(r'preds_(\w+)_fold\d+_(.+)_week_(\d+)', filename)
        if match:
            model = match.group(1).upper()  # LR, XGB, RF
            file_week = int(match.group(3))      # Week number
        else:
            print(f"Warning: Could not parse model/week from {filename}")
            continue
            
        # Filter by week range
        if file_week < start_week or file_week > end_week:
            continue
        
        # Standardize column names
        if 'id_student' in df.columns and 'student_id' not in df.columns:
            df['student_id'] = df['id_student']
        if 'y' in df.columns and 'y_true' not in df.columns:
            df['y_true'] = df['y']
        if 'p' in df.columns and 'y_proba' not in df.columns:
            df['y_proba'] = df['p']
            
        # Add metadata
        df['model'] = model
        df['week'] = file_week
        
        # Ensure required columns exist
        required_cols = ['student_id', 'y_true', 'y_proba', 'model', 'week']
        if all(col in df.columns for col in required_cols):
            dfs.append(df[required_cols])
        else:
            print(f"Warning: Missing required columns in {filename}")
    
    if not dfs:
        raise ValueError(f"No valid prediction files found for weeks {start_week}-{end_week}")
    
    df = pd.concat(dfs, ignore_index=True)
    weeks = list(range(start_week, end_week+1))
    
    os.makedirs("outputs/figs", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)
    ci = topk_curve_ci(df, weeks=weeks, B=B, seed=seed)
    ci.to_csv(out_csv, index=False)
    plot_topk_ci(ci, out_png)


def plot_reliability_with_ci(week=8, model="lr", n_bins=10, B=2000, seed=42,
                            out_png=None, preds_glob="outputs/lomo/*.parquet", 
                            df_preds=None, out_dir="outputs/figs"):
    """
    Plot reliability diagram with confidence intervals using MP inference.
    
    Parameters:
    - week: int, week to analyze
    - model: str, model name ("lr", "xgb", "rf") - only used if df_preds is None
    - n_bins: int, number of bins for reliability diagram
    - B: int, number of bootstrap samples
    - seed: int, random seed
    - out_png: str, output PNG file path (auto-generated if None)
    - preds_glob: str, glob pattern for prediction files - only used if df_preds is None
    - df_preds: DataFrame, concatenated predictions (if provided, ignores preds_glob)
    - out_dir: str, output directory for plots
    """
    # Support both DataFrame input and file glob pattern
    if df_preds is not None:
        # New mode: DataFrame input, plot all models
        return _plot_reliability_from_df(df_preds, week, n_bins, B, seed, out_dir)
    else:
        # Legacy mode: file glob pattern, single model
        if out_png is None:
            out_png = f"outputs/figs/reliability_week_{week}_{model}_ci.png"
        
        os.makedirs("outputs/figs", exist_ok=True)
        
        # Get CI data using existing function
        ci_data = make_reliability_ci(preds_glob=preds_glob, week=week, n_bins=n_bins, B=B, seed=seed)
        
        # Filter for specific model
        df_model = ci_data[ci_data['model'] == model].copy()
        if df_model.empty:
            print(f"No data found for model {model} at week {week}")
            return
        
        # Create plot
        plt.figure(figsize=(6.8, 3.6), dpi=300)
        
        # Identity line
        xs = np.linspace(0, 1, 200)
        plt.plot(xs, xs, linestyle="--", linewidth=1, color='gray', alpha=0.7, label='Perfect calibration')
        
        # Sort by center for proper line plotting
        df_model = df_model.sort_values('center')
        
        # Plot reliability curve with CI
        plt.plot(df_model['center'], df_model['acc_mean'], 'o-', label=f'{model.upper()} reliability', linewidth=2)
        plt.fill_between(df_model['center'], df_model['acc_lo'], df_model['acc_hi'], 
                         alpha=0.25, label='95% CI')
        
        plt.xlabel("Predicted probability")
        plt.ylabel("Observed fraction (positives)")
        plt.title(f"Reliability (Week {week}) with 95% CI")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
        
        print(f"Saved reliability plot to: {out_png}")


def _plot_reliability_from_df(df_preds, week, n_bins=10, B=2000, seed=42, out_dir="outputs/figs"):
    """
    Plot reliability diagram for all models from concatenated DataFrame.
    Uses dynamic week titles and outputs to: reliability_week_{week}_compare_ci.png
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # Standardize column names
    df = df_preds.copy()
    if 'id_student' in df.columns and 'student_id' not in df.columns:
        df['student_id'] = df['id_student']
    if 'y' in df.columns and 'y_true' not in df.columns:
        df['y_true'] = df['y']
    if 'p' in df.columns and 'y_proba' not in df.columns:
        df['y_proba'] = df['p']
    
    # Validate week consistency before filtering
    if 'week' in df.columns:
        unique_weeks = sorted(df['week'].unique())
        if len(unique_weeks) > 1:
            print(f"Warning: DataFrame contains multiple weeks: {unique_weeks}")
    
    # Filter by week and validate
    data_w = df[df["week"] == week].copy()
    if data_w.empty:
        raise ValueError(f"No data found for week {week}. Available weeks: {unique_weeks if 'week' in df.columns else 'no week column'}")
    
    assert data_w["week"].nunique() == 1 and int(data_w["week"].iloc[0]) == week, \
        f"Week-mismatch: found weeks={sorted(data_w['week'].unique())}, expected {week}"
    
    # Compute reliability CI for all models
    ci_data = reliability_week_ci(data_w, week=week, n_bins=n_bins, B=B, seed=seed)
    
    # Create plot comparing all models
    out_png = f"{out_dir}/reliability_week_{week}_compare_ci.png"
    plot_reliability_week_ci(ci_data, week=week, out_png=out_png)
    
    return out_png


def plot_decision_curves_with_ci(preds_dir="outputs/lomo",
                                 weeks=range(8,13),
                                 thresholds=np.linspace(0.01, 0.99, 50),
                                 budgets=list(range(1,31)),   # percent
                                 cost_ratio_fp_over_tp=0.25,   # 1:4
                                 B=2000, seed=42,
                                 out="outputs/figs/decision_curve_weeks_8_12_ci.png"):
    """
    Load predictions, compute student-clustered bootstrap CIs per LOMO fold,
    aggregate across folds unweighted, and plot two subplots with mean±95%CI.
    """
    import glob
    
    # Load and prepare data
    # First try to find concatenated file
    concat_file = os.path.join(preds_dir, "preds_concat.csv")
    if os.path.exists(concat_file):
        df_temp = pd.read_csv(concat_file)
        # Normalize column names
        if 'id_student' in df_temp.columns:
            df_temp = df_temp.rename(columns={'id_student': 'student_id'})
        if 'y' in df_temp.columns:
            df_temp = df_temp.rename(columns={'y': 'y_true'})
        if 'p' in df_temp.columns:
            df_temp = df_temp.rename(columns={'p': 'y_proba'})
        df_list = [df_temp]
    else:
        csv_files = glob.glob(os.path.join(preds_dir, "*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {preds_dir}")
        
        df_list = []
        for f in csv_files:
            df_temp = pd.read_csv(f)
            # Normalize column names
            if 'id_student' in df_temp.columns:
                df_temp = df_temp.rename(columns={'id_student': 'student_id'})
            if 'y' in df_temp.columns:
                df_temp = df_temp.rename(columns={'y': 'y_true'})
            if 'p' in df_temp.columns:
                df_temp = df_temp.rename(columns={'p': 'y_proba'})
            df_list.append(df_temp)
    
    df = pd.concat(df_list, ignore_index=True)
    df = df[df['week'].isin(weeks)].copy()
    
    # Normalize model names
    model_map = {'lr': 'LR', 'xgb': 'XGB', 'rf': 'RF'}
    df['model'] = df['model'].map(model_map).fillna(df['model'])
    
    # Remove rows with missing model
    df = df.dropna(subset=['model']).copy()
    
    models = sorted(df['model'].unique())
    folds = df[['code_module', 'code_presentation']].drop_duplicates()
    folds_list = [(row['code_module'], row['code_presentation']) for _, row in folds.iterrows()]
    n_folds = len(folds_list)
    
    print(f"Loaded {len(df)} predictions across {n_folds} folds")
    
    # Calculate overall prevalence
    prevalence = df['y_true'].mean()
    print(f"Prevalence (weeks {min(weeks)}-{max(weeks)}): {prevalence:.3f}")
    
    # Storage for bootstrap results
    threshold_results = {model: [] for model in models}  # List of arrays [B x n_thresholds]
    budget_results = {model: [] for model in models}    # List of arrays [B x n_budgets]
    
    rng = np.random.default_rng(seed)
    
    # Bootstrap per fold
    for fold_idx, (mod, pres) in enumerate(folds_list):
        fold_data = df[(df['code_module'] == mod) & (df['code_presentation'] == pres)].copy()
        if fold_data.empty:
            continue
            
        for model in models:
            model_data = fold_data[fold_data['model'] == model].copy()
            if model_data.empty:
                continue
                
            fold_nb_threshold = []
            fold_nb_budget = []
            
            for b in range(B):
                # Student-clustered bootstrap
                students = model_data['student_id'].unique()
                boot_students = rng.choice(students, size=len(students), replace=True)
                boot_data = model_data[model_data['student_id'].isin(boot_students)].copy()
                
                if boot_data.empty:
                    fold_nb_threshold.append(np.full(len(thresholds), np.nan))
                    fold_nb_budget.append(np.full(len(budgets), np.nan))
                    continue
                
                # Threshold-based net benefit
                nb_thresh = []
                for pt in thresholds:
                    week_nbs = []
                    w = pt / (1 - pt) if pt < 1.0 else np.inf
                    
                    for week in weeks:
                        week_data = boot_data[boot_data['week'] == week]
                        if week_data.empty:
                            continue
                            
                        y_true = week_data['y_true'].values
                        y_proba = week_data['y_proba'].values
                        
                        pred = (y_proba >= pt).astype(int)
                        tp = np.sum((y_true == 1) & (pred == 1))
                        fp = np.sum((y_true == 0) & (pred == 1))
                        n = len(y_true)
                        
                        if n > 0:
                            nb = tp/n - w * fp/n
                            week_nbs.append(nb)
                    
                    if week_nbs:
                        nb_thresh.append(np.mean(week_nbs))
                    else:
                        nb_thresh.append(np.nan)
                
                fold_nb_threshold.append(nb_thresh)
                
                # Budget-based net benefit
                nb_budg = []
                for k_pct in budgets:
                    week_nbs = []
                    
                    for week in weeks:
                        week_data = boot_data[boot_data['week'] == week]
                        if week_data.empty:
                            continue
                            
                        y_true = week_data['y_true'].values
                        y_proba = week_data['y_proba'].values
                        
                        n = len(y_true)
                        k = max(1, int(np.floor(k_pct/100.0 * n)))
                        
                        if k > 0:
                            top_k_idx = np.argsort(-y_proba)[:k]
                            tp_k = np.sum(y_true[top_k_idx] == 1)
                            fp_k = np.sum(y_true[top_k_idx] == 0)
                            
                            nb = tp_k/n - cost_ratio_fp_over_tp * fp_k/n
                            week_nbs.append(nb)
                    
                    if week_nbs:
                        nb_budg.append(np.mean(week_nbs))
                    else:
                        nb_budg.append(np.nan)
                
                fold_nb_budget.append(nb_budg)
            
            # Store fold results
            threshold_results[model].append(np.array(fold_nb_threshold))  # [B x n_thresholds]
            budget_results[model].append(np.array(fold_nb_budget))        # [B x n_budgets]
    
    # Aggregate across folds (average per bootstrap iteration)
    final_threshold_results = {}
    final_budget_results = {}
    
    for model in models:
        if threshold_results[model]:
            # Average across folds for each bootstrap iteration
            stacked = np.stack(threshold_results[model], axis=0)  # [n_folds x B x n_thresholds]
            averaged = np.nanmean(stacked, axis=0)  # [B x n_thresholds]
            final_threshold_results[model] = averaged
        
        if budget_results[model]:
            stacked = np.stack(budget_results[model], axis=0)  # [n_folds x B x n_budgets]
            averaged = np.nanmean(stacked, axis=0)  # [B x n_budgets]
            final_budget_results[model] = averaged
    
    # Calculate confidence intervals
    threshold_stats = {}
    budget_stats = {}
    
    for model in models:
        if model in final_threshold_results:
            data = final_threshold_results[model]
            threshold_stats[model] = {
                'mean': np.nanmean(data, axis=0),
                'lo': np.nanpercentile(data, 2.5, axis=0),
                'hi': np.nanpercentile(data, 97.5, axis=0)
            }
        
        if model in final_budget_results:
            data = final_budget_results[model]
            budget_stats[model] = {
                'mean': np.nanmean(data, axis=0),
                'lo': np.nanpercentile(data, 2.5, axis=0),
                'hi': np.nanpercentile(data, 97.5, axis=0)
            }
    
    # Baseline calculations
    treat_all_threshold = []
    for pt in thresholds:
        w = pt / (1 - pt) if pt < 1.0 else np.inf
        nb_all = prevalence - (1 - prevalence) * w
        treat_all_threshold.append(nb_all)
    
    treat_all_budget = prevalence - cost_ratio_fp_over_tp * (1 - prevalence)
    
    # Plotting
    os.makedirs("outputs/figs", exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left panel: Threshold-based
    colors = ['C0', 'C1', 'C2']
    for i, model in enumerate(models):
        if model in threshold_stats:
            stats = threshold_stats[model]
            ax1.plot(thresholds, stats['mean'], label=model, color=colors[i])
            ax1.fill_between(thresholds, stats['lo'], stats['hi'], alpha=0.2, color=colors[i])
    
    ax1.plot(thresholds, treat_all_threshold, '--', color='gray', label='Treat All')
    ax1.axhline(y=0, linestyle='--', color='black', label='Treat None')
    
    ax1.set_xlabel('Risk Threshold')
    ax1.set_ylabel('Net Benefit')
    ax1.set_title('Decision Curve Analysis (weeks 8–12)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Right panel: Budget-based
    for i, model in enumerate(models):
        if model in budget_stats:
            stats = budget_stats[model]
            ax2.plot(budgets, stats['mean'], label=model, color=colors[i])
            ax2.fill_between(budgets, stats['lo'], stats['hi'], alpha=0.2, color=colors[i])
    
    ax2.axhline(y=treat_all_budget, linestyle='--', color='gray', label='Treat All')
    ax2.axhline(y=0, linestyle='--', color='black', label='Treat None')
    
    ax2.set_xlabel('Budget k (%)')
    ax2.set_ylabel('Net Benefit')
    ax2.set_title('Net Benefit vs Budget (cost ratio 1:4.0)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.savefig("outputs/figs/decision_curve_ci.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved decision curve figure with 95% CIs -> {out}")
    return out