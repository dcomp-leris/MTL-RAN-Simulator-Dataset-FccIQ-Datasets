"""Evaluation metrics (physical units, imbalance-aware), seed statistics and paired tests."""

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef)
from scipy import stats

from fciq.config import MAPE_MIN_ABS_RATIO


def regression_metrics(y_true, y_pred):
    """All inputs in ORIGINAL physical units."""
    y_true = np.asarray(y_true, dtype=float); y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mse = float(np.mean(err ** 2)); rmse = float(np.sqrt(mse)); mae = float(np.mean(np.abs(err)))
    rng = float(y_true.max() - y_true.min()); std = float(y_true.std())
    ss_res = float(np.sum(err ** 2)); ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    out = {
        'mae': mae, 'rmse': rmse, 'mse': mse,
        'nmae': mae / rng if rng > 0 else np.nan,
        'nrmse_range': rmse / rng if rng > 0 else np.nan,
        'nrmse_std': rmse / std if std > 0 else np.nan,
        'r2': 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        'p95_abs_err': float(np.percentile(np.abs(err), 95)),
    }
    absy = np.abs(y_true)
    one_signed = np.all(y_true > 0) or np.all(y_true < 0)
    if one_signed and absy.min() >= MAPE_MIN_ABS_RATIO * absy.max():
        out['mape'] = float(np.mean(np.abs(err) / absy) * 100)
        out['smape'] = float(np.mean(2 * np.abs(err) / (absy + np.abs(y_pred) + 1e-12)) * 100)
    else:                                   # crosses / approaches zero -> not meaningful
        out['mape'] = np.nan; out['smape'] = np.nan
    return out


def classification_metrics(y_true, y_prob, thr=0.5):
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred) if both else np.nan,
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'specificity': tn / (tn + fp) if (tn + fp) else np.nan,
        'fnr': fn / (fn + tp) if (fn + tp) else np.nan,
        'fpr': fp / (fp + tn) if (fp + tn) else np.nan,
        'mcc': matthews_corrcoef(y_true, y_pred) if both else np.nan,
        'roc_auc': roc_auc_score(y_true, y_prob) if both else np.nan,
        'pr_auc': average_precision_score(y_true, y_prob) if both else np.nan,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'n_pos': int((y_true == 1).sum()), 'n_neg': int((y_true == 0).sum()),
    }


def summarize_over_seeds(df, group_cols, metric_cols):
    rows = []
    for key, g in df.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(group_cols, key)); r['n_seeds'] = len(g)
        for m in metric_cols:
            if m not in g.columns: continue
            v = pd.to_numeric(g[m], errors='coerce').dropna().values
            n = len(v)
            if n == 0: continue
            mean = float(v.mean()); sd = float(v.std(ddof=1)) if n > 1 else 0.0
            half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
            r[f'{m}_mean'] = mean; r[f'{m}_std'] = sd
            r[f'{m}_ci95_low'] = mean - half if n > 1 else np.nan
            r[f'{m}_ci95_high'] = mean + half if n > 1 else np.nan
            r[f'{m}_fmt'] = f"{mean:.4g} ± {sd:.2g}"
        rows.append(r)
    return pd.DataFrame(rows)


def paired_tests(df, id_col, ref, metric_cols, pair_col='seed', extra_group=None):
    """Paired over seeds: other - ref.  Wilcoxon needs n>=6 for p<0.05 (two-sided)."""
    rows = []
    groups = [((), df)] if extra_group is None else df.groupby(extra_group, sort=False)
    for gkey, gdf in groups:
        gkey = gkey if isinstance(gkey, tuple) else (gkey,)
        a_df = gdf[gdf[id_col] == ref]
        for other in gdf[id_col].unique():
            if other == ref: continue
            b_df = gdf[gdf[id_col] == other]
            mg = a_df.merge(b_df, on=pair_col, suffixes=('_ref', '_oth'))
            for m in metric_cols:
                if f'{m}_ref' not in mg.columns: continue
                a = pd.to_numeric(mg[f'{m}_ref'], errors='coerce').values
                b = pd.to_numeric(mg[f'{m}_oth'], errors='coerce').values
                ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
                n = len(a)
                if n < 2: continue
                d = b - a
                t_p = stats.ttest_rel(b, a).pvalue if np.any(d != 0) else 1.0
                try:
                    w_p = stats.wilcoxon(b, a).pvalue if np.any(d != 0) else 1.0
                except Exception:
                    w_p = np.nan
                r = dict(zip(extra_group or [], gkey))
                r.update({'reference': ref, 'other': other, 'metric': m, 'n_pairs': n,
                          'ref_mean': a.mean(), 'other_mean': b.mean(),
                          'mean_diff(other-ref)': d.mean(), 'std_diff': d.std(ddof=1),
                          'cohen_dz': d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan,
                          'p_ttest_rel': t_p, 'p_wilcoxon': w_p})
                rows.append(r)
    return pd.DataFrame(rows)
