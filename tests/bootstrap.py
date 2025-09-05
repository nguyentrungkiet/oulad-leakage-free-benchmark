from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

def ece_equal_width(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Bin scores in [0,1] into n_bins equal-width bins.
    ECE = sum_k (n_k/N) * |acc_k - conf_k|
    Skip empty bins.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    inds = np.digitize(y_prob, bins) - 1
    N = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        mask = inds == b
        n_k = mask.sum()
        if n_k == 0:
            continue
        acc_k = y_true[mask].mean()
        conf_k = y_prob[mask].mean()
        ece += (n_k / N) * abs(acc_k - conf_k)
    return float(ece)

def metrics_for_week(df_week: pd.DataFrame, y_col="y_true", p_col="y_proba", n_bins: int = 10) -> dict:
    """
    Return: {'auc':..., 'pr_auc':..., 'brier':..., 'ece':...}
    If ROC/PR undefined (all labels equal), set those to np.nan.
    """
    y = df_week[y_col].to_numpy()
    p = df_week[p_col].to_numpy()
    brier = float(np.mean((y - p) ** 2))
    ece = ece_equal_width(y, p, n_bins=n_bins)
    if np.all(y == y[0]):
        auc = np.nan
        pr = np.nan
    else:
        auc = float(roc_auc_score(y, p))
        pr  = float(average_precision_score(y, p))
    return {"auc": auc, "pr_auc": pr, "brier": brier, "ece": ece}

def metrics_macro_by_weeks(df_weeks: pd.DataFrame, week_col="week", weeks=range(8,13), y_col="y_true", p_col="y_proba", n_bins: int = 10) -> dict:
    """
    Compute per-week metrics then macro-average over available weeks.
    Skip weeks with N==0. For AUC/PR-AUC, average over non-NaN weeks only.
    """
    rows = []
    for w in weeks:
        wdf = df_weeks[df_weeks[week_col] == w]
        if len(wdf) == 0:
            continue
        rows.append(metrics_for_week(wdf, y_col=y_col, p_col=p_col, n_bins=n_bins))
    if not rows:
        return {"auc": np.nan, "pr_auc": np.nan, "brier": np.nan, "ece": np.nan}
    agg = {}
    for key in ["auc", "pr_auc", "brier", "ece"]:
        vals = np.array([r[key] for r in rows], dtype=float)
        if key in ("auc", "pr_auc"):
            vals = vals[~np.isnan(vals)]
            agg[key] = float(np.nan) if len(vals) == 0 else float(vals.mean())
        else:
            agg[key] = float(vals.mean())
    return agg

def _fold_id(df: pd.DataFrame) -> pd.Series:
    return df["code_module"].astype(str) + "_" + df["code_presentation"].astype(str)

def bootstrap_one_fold_model(df_fold_model: pd.DataFrame, B: int = 5000, seed: int = 42, weeks=range(8,13), n_bins: int = 10) -> pd.DataFrame:
    """
    df_fold_model: columns ['student_id','week','y_true','y_proba'] for ONE model and ONE test MP.
    Student-level bootstrap with replacement. Keep all weeks for sampled students.
    Return DataFrame ['iter','auc','pr_auc','brier','ece'] of length <= B (degenerate weeks yield NaNs for auc/pr_auc).
    """
    rng = np.random.RandomState(seed)
    students = df_fold_model["student_id"].dropna().astype(str).unique()
    n = len(students)
    out = []
    for b in range(B):
        samp = rng.choice(students, size=n, replace=True)
        sdf = df_fold_model[df_fold_model["student_id"].astype(str).isin(samp)]
        m = metrics_macro_by_weeks(sdf, weeks=weeks, n_bins=n_bins)
        m["iter"] = b
        out.append(m)
    return pd.DataFrame(out, columns=["iter","auc","pr_auc","brier","ece"])

def bootstrap_across_folds(df_preds: pd.DataFrame, B: int = 5000, seed: int = 42, weeks=range(8,13), n_bins: int = 10):
    """
    df_preds columns:
    ['student_id','model','week','y_true','y_proba','code_module','code_presentation']
    For b=0..B-1:
      For each fold (MP) and each model: run student-level bootstrap with rng seeded by (seed, b, fold_idx, model).
      Average metrics across folds (unweighted) per model for that same iteration b.
      Compute deltas: (XGB-LR) and (RF-LR) for AUC and PR-AUC at iteration b.
    Return:
      boot_models: ['iter','model','auc','pr_auc','brier','ece']
      boot_deltas: ['iter','pair','auc_delta','pr_delta']
    """
    df = df_preds.copy()
    df["fold"] = _fold_id(df)
    folds = sorted(df["fold"].unique())
    models = sorted(df["model"].astype(str).str.upper().unique())
    boot_models = []
    boot_deltas = []
    for b in range(B):
        fold_metrics = {m: [] for m in models}
        for f_idx, f in enumerate(folds):
            dff = df[df["fold"] == f]
            for m in models:
                dfm = dff[dff["model"].astype(str).str.upper() == m][["student_id","week","y_true","y_proba"]].copy()
                # single-sample bootstrap using iter-specific seed for reproducibility across folds
                mdf = bootstrap_one_fold_model(dfm, B=1, seed=seed + b + 1_000_000*f_idx + hash(m)%999, weeks=weeks, n_bins=n_bins)
                fold_metrics[m].append(mdf.iloc[0][["auc","pr_auc","brier","ece"]].to_dict())
        # average across folds
        for m in models:
            arr = pd.DataFrame(fold_metrics[m])
            boot_models.append({
                "iter": b, "model": m,
                "auc": float(arr["auc"].mean(skipna=True)),
                "pr_auc": float(arr["pr_auc"].mean(skipna=True)),
                "brier": float(arr["brier"].mean(skipna=True)),
                "ece": float(arr["ece"].mean(skipna=True)),
            })
        # deltas (only if LR is present)
        if "LR" in models:
            def _mean(metric, name):
                return next(x for x in boot_models[::-1] if x["iter"]==b and x["model"]==name)[metric]
            for pair in [("XGB","LR"), ("RF","LR")]:
                if all(p in models for p in pair):
                    boot_deltas.append({
                        "iter": b, "pair": f"{pair[0]}-{pair[1]}",
                        "auc_delta": _mean("auc", pair[0]) - _mean("auc", pair[1]),
                        "pr_delta":  _mean("pr_auc", pair[0]) - _mean("pr_auc", pair[1]),
                    })
    return pd.DataFrame(boot_models), pd.DataFrame(boot_deltas)
