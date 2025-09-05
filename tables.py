def latex_bootstrap_ci_table(ci_deltas_csv: str,
                             caption="Clustered bootstrap mean gaps and 95% CIs (weeks 8--12; student-level; B=5000).",
                             label="tab:ci") -> str:
    """
    Read *_deltas_*.csv and return a LaTeX table block with 4 rows:
    XGB-LR (AUC), RF-LR (AUC), XGB-LR (PR-AUC), RF-LR (PR-AUC).
    """
    import pandas as pd
    df = pd.read_csv(ci_deltas_csv)
    def row(pair, col, nice):
        s = df[(df["pair"]==pair) & (df["metric"]==col)].iloc[0]
        return f"{pair.replace('-', '$-$')} ({nice}) & {s['mean']:.4f} & [{s['lo']:.4f}, {s['hi']:.4f}] \\\\"
    lines = [
        row("XGB-LR","auc_delta","AUC"),
        row("RF-LR","auc_delta","AUC"),
        row("XGB-LR","pr_delta","PR-AUC"),
        row("RF-LR","pr_delta","PR-AUC"),
    ]
    body = "\n".join(lines)
    return rf"""\begin{{table}}[t]
\centering
\caption{{{caption}}}
\label{{{label}}}
\begin{{tabular}}{{lcc}}
\toprule
Pair \& Metric & $\Delta$Mean & 95\% CI \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}"""