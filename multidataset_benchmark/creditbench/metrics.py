"""Shared evaluation metrics, threshold optimization, and 6-metric synthetic fidelity suite."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Include fine low-end cutoffs (0.001-0.04) so ultra-imbalanced datasets like 0.17% fraud
# can select their true F1-optimal cutoff on untouched real probabilities.
THRESHOLDS = np.concatenate([[0.001, 0.002, 0.005], np.linspace(0.01, 0.95, 95)])


def select_validation_threshold(y_true, probabilities) -> float:
    """Vectorized F1-maximizing cutoff on validation set; ties pick the lowest cutoff."""
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probabilities, dtype=float)
    preds = p[:, None] >= THRESHOLDS
    tp = (preds & y[:, None]).sum(axis=0)
    denom = preds.sum(axis=0) + y.sum()
    f1s = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom != 0)
    return float(THRESHOLDS[int(np.argmax(f1s))])


def compute_metrics(y_true, probabilities, cutoff: float) -> dict:
    """Computes full binary classification + ranking metrics and confusion counts."""
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probabilities, dtype=float)
    preds = p >= cutoff
    tp = int((preds & y).sum())
    fp = int((preds & ~y).sum())
    fn = int((~preds & y).sum())
    tn = int((~preds & ~y).sum())

    def div(a, b):
        return float(a / b) if b else 0.0

    rec = div(tp, tp + fn)
    spec = div(tn, tn + fp)
    prec = div(tp, tp + fp)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    acc = div(tp + tn, len(y))
    bal_acc = 0.5 * (rec + spec)
    ap = float(average_precision_score(y, p)) if y.any() and (~y).any() else 0.0
    auc_v = float(roc_auc_score(y, p)) if y.any() and (~y).any() else 0.5
    return dict(
        average_precision=ap,
        roc_auc=auc_v,
        f1=f1,
        precision=prec,
        recall=rec,
        accuracy=acc,
        balanced_accuracy=bal_acc,
        queue_rate=float(preds.mean()),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def compute_fidelity(
    real_pos: pd.DataFrame,
    syn_pos: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int,
    c2st_max_rows: int = 4000,
) -> dict:
    """6-metric synthetic fidelity audit:
    - median/max 2-sample KS across numeric features
    - median Total Variation Distance across categorical features (NaN if pure numeric)
    - mean boundary-clamping rate across top-variance numeric features
    - correlation matrix Frobenius norm error across numeric features
    - 5-fold HistGB Classifier Two-Sample Test (C2ST) ROC-AUC (0.50 = indistinguishable)
    """
    if len(syn_pos) < 20 or len(real_pos) < 20:
        return dict(
            median_ks_num=np.nan,
            max_ks_num=np.nan,
            median_tvd_cat=np.nan,
            boundary_clamp_pct=np.nan,
            corr_frob_err=np.nan,
            c2st_auc=np.nan,
        )

    # 1. Numeric KS
    ks_vals = []
    clamp_rates = []
    for c in num_cols:
        r_col = pd.to_numeric(real_pos[c], errors="coerce").dropna()
        s_col = pd.to_numeric(syn_pos[c], errors="coerce").dropna()
        if len(r_col) < 5 or len(s_col) < 5:
            continue
        ks_vals.append(float(ks_2samp(r_col, s_col).statistic))
        lo, hi = float(r_col.min()), float(r_col.max())
        span = hi - lo
        if span > 1e-9:
            tol = 0.005 * span
            clamp_rates.append(float(((s_col <= lo + tol) | (s_col >= hi - tol)).mean()))

    # 2. Categorical TVD
    tvd_vals = []
    for c in cat_cols:
        p = real_pos[c].astype(str).value_counts(normalize=True)
        q = syn_pos[c].astype(str).value_counts(normalize=True)
        idx = p.index.union(q.index)
        tvd = 0.5 * float(np.abs(p.reindex(idx, fill_value=0.0) - q.reindex(idx, fill_value=0.0)).sum())
        tvd_vals.append(tvd)

    # 3. Correlation matrix Frobenius error (on up to 40 highest-variance numeric cols for speed on 188-col AMEX)
    corr_cols = num_cols
    if len(corr_cols) > 40:
        stds = real_pos[num_cols].std(numeric_only=True).sort_values(ascending=False)
        corr_cols = list(stds.head(40).index)
    c_real = real_pos[corr_cols].corr().fillna(0.0).to_numpy(dtype=float)
    c_syn = syn_pos[corr_cols].corr().fillna(0.0).to_numpy(dtype=float)
    corr_frob = float(np.linalg.norm(c_real - c_syn, ord="fro"))

    # 4. Classifier Two-Sample Test (C2ST)
    rng = np.random.default_rng(seed)
    n_c2 = min(len(real_pos), len(syn_pos), c2st_max_rows)
    r_sub = real_pos.iloc[rng.choice(len(real_pos), n_c2, replace=False)]
    s_sub = syn_pos.iloc[rng.choice(len(syn_pos), n_c2, replace=False)]
    # Encode numerics + ordinal-mapped categories for C2ST HistGB
    Xr = pd.DataFrame(index=range(n_c2))
    Xs = pd.DataFrame(index=range(n_c2))
    for c in num_cols:
        Xr[c] = pd.to_numeric(r_sub[c], errors="coerce").to_numpy(dtype=np.float32)
        Xs[c] = pd.to_numeric(s_sub[c], errors="coerce").to_numpy(dtype=np.float32)
    for c in cat_cols:
        comb = pd.concat([r_sub[c].astype(str), s_sub[c].astype(str)], ignore_index=True)
        codes = pd.Categorical(comb).codes.astype(np.float32)
        Xr[c] = codes[:n_c2]
        Xs[c] = codes[n_c2:]
    X_c2 = np.vstack([Xr.to_numpy(dtype=np.float32), Xs.to_numpy(dtype=np.float32)])
    y_c2 = np.r_[np.zeros(n_c2, dtype=int), np.ones(n_c2, dtype=int)]

    aucs = []
    n_splits = min(5, max(2, n_c2 // 10))
    msl = min(20, max(2, n_c2 // 15))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X_c2, y_c2):
        clf = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, min_samples_leaf=msl, random_state=seed)
        clf.fit(X_c2[tr], y_c2[tr])
        aucs.append(roc_auc_score(y_c2[te], clf.predict_proba(X_c2[te])[:, 1]))

    return dict(
        median_ks_num=float(np.median(ks_vals)) if ks_vals else np.nan,
        max_ks_num=float(np.max(ks_vals)) if ks_vals else np.nan,
        median_tvd_cat=float(np.median(tvd_vals)) if tvd_vals else np.nan,
        boundary_clamp_pct=float(np.mean(clamp_rates)) if clamp_rates else np.nan,
        corr_frob_err=corr_frob,
        c2st_auc=float(np.mean(aucs)),
    )
