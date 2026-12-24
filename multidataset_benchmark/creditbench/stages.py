"""All 8 checkpointed experimental stages for each Kaggle credit/fraud dataset.

Stages:
  1. eda             - Schema profile, class balance, missingness audit, target correlations
  2. leak_audit      - Broad 10-model leakage gap + controlled 5-split duplicate-safe ROS leak audit
  3. threshold_cv    - Leak-free k-fold CV (real & in-fold SMOTE/SMOTE-NC) vs leaky SMOTE-before-CV + 5-split test curves
  4. explainability  - LightGBM exact TreeSHAP + untouched-test permutation importance
  5. balance_control - 5-split Baseline vs class_weight='balanced' vs ROS vs SMOTE/SMOTE-NC
  6. generators      - Per-seed checkpointed AGSS, Converged TabDDPM (MLP+Trf), CTGAN (raw/QT/rejection), TVAE,
                       6-metric fidelity suite, and controlled CTGAN size-scaling (unconditional vs prior-matched)
  7. neural          - Per-job checkpointed MLP + Tabular Transformer on Real & key generated tables + lr*batch tuning
  8. report          - Generates 9 publication figures and compiles the self-contained PDF report
"""

from __future__ import annotations

import json
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler, SMOTENC
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .classifiers import CORE_MODELS, make_broad_leak_models, make_core_models
from .config import DATASET_SPECS, RunConfig
from .datasets import LoadedDataset, load_dataset
from .generators import (
    agss_interpolate,
    fit_all_rows_ctgan,
    fit_sample_ctgan_defaulters,
    fit_sample_tvae_defaulters,
    sample_ctgan_rejection,
    select_agss_density,
    train_and_sample_diffusion,
)
from .hardware import (
    atomic_write_csv,
    atomic_write_json,
    detect_hardware,
    is_stage_done,
    mark_stage_done,
    release_memory,
)
from .metrics import compute_fidelity, compute_metrics, select_validation_threshold
from .neural import DL_MODELS, fit_neural_classifier
from .preprocess import GeneratorSchema, TabularPreprocessor, make_partitions


# =====================================================================================
# SHARED HELPERS
# =====================================================================================
def _resample_smote_or_smotenc(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int,
    max_added_rows: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Applies SMOTE (pure-numeric) or SMOTE-NC (mixed) strictly on training fold after training-only imputation."""
    schema = GeneratorSchema().fit(df_tr[num_cols + cat_cols], num_cols, cat_cols, seed=seed)
    clean = schema.impute_clean(df_tr[num_cols + cat_cols])

    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    if n_pos < 6 or n_pos >= n_neg:
        return clean, y_tr.copy()

    target_pos = n_neg
    if max_added_rows is not None:
        target_pos = min(n_neg, n_pos + max_added_rows)
    if target_pos <= n_pos:
        return clean, y_tr.copy()

    k_neighbors = min(5, max(1, n_pos - 1))
    sc = StandardScaler().fit(clean[num_cols].to_numpy(dtype=np.float64))
    z_df = clean.copy()
    z_df[num_cols] = sc.transform(clean[num_cols].to_numpy(dtype=np.float64))

    if not cat_cols:
        sm = SMOTE(sampling_strategy={1: target_pos}, k_neighbors=k_neighbors, random_state=seed)
        X_res, y_res = sm.fit_resample(z_df[num_cols], y_tr)
        out = pd.DataFrame(sc.inverse_transform(X_res), columns=num_cols).astype(np.float32)
    else:
        cat_idx = [z_df.columns.get_loc(c) for c in cat_cols]
        sm = SMOTENC(
            categorical_features=cat_idx,
            sampling_strategy={1: target_pos},
            k_neighbors=k_neighbors,
            random_state=seed,
        )
        X_res, y_res = sm.fit_resample(z_df, y_tr)
        out = pd.DataFrame(X_res, columns=z_df.columns)
        out[num_cols] = sc.inverse_transform(out[num_cols].to_numpy(dtype=np.float64)).astype(np.float32)
        for c in cat_cols:
            out[c] = out[c].astype(str)
    return out[num_cols + cat_cols], np.asarray(y_res, dtype=np.int8)


def _eval_core_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    cfg: RunConfig,
    n_jobs: int,
    extra_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for mname, model in make_core_models(seed, cfg, n_jobs).items():
        t0 = time.time()
        model.fit(X_tr, y_tr)
        va_p = model.predict_proba(X_va)[:, 1]
        te_p = model.predict_proba(X_te)[:, 1]
        cutoff = select_validation_threshold(y_va, va_p)
        mv = compute_metrics(y_te, te_p, cutoff)
        m5 = compute_metrics(y_te, te_p, 0.50)
        rows.append(
            dict(
                **extra_meta,
                model=mname,
                cutoff=cutoff,
                fit_seconds=round(time.time() - t0, 2),
                average_precision=mv["average_precision"],
                roc_auc=mv["roc_auc"],
                f1_val_cutoff=mv["f1"],
                precision_val_cutoff=mv["precision"],
                recall_val_cutoff=mv["recall"],
                accuracy_val_cutoff=mv["accuracy"],
                balanced_accuracy_val_cutoff=mv["balanced_accuracy"],
                queue_rate_val_cutoff=mv["queue_rate"],
                f1_05=m5["f1"],
                precision_05=m5["precision"],
                recall_05=m5["recall"],
                accuracy_05=m5["accuracy"],
                balanced_accuracy_05=m5["balanced_accuracy"],
            )
        )
    return rows


def _cap_added_count(n_neg: int, n_pos: int, cfg: RunConfig, spec_max: int) -> int:
    """Exact 50/50 needed rows, capped cleanly for ultra-imbalanced / large datasets."""
    needed = max(1, n_neg - n_pos)
    cap = spec_max
    if cfg.max_gen_rows_cap is not None:
        cap = min(cap, cfg.max_gen_rows_cap)
    return int(min(needed, cap))


# =====================================================================================
# STAGE 1: EDA & CORRELATIONS
# =====================================================================================
def stage_eda(ds: LoadedDataset, stage_dir: Path, cfg: RunConfig, hw: dict):
    stage_dir.mkdir(parents=True, exist_ok=True)
    df = ds.frame
    y = df[ds.target_col].to_numpy()
    feats = ds.feature_cols

    # Duplicate feature vector audit
    hashes = pd.util.hash_pandas_object(df[feats], index=False)
    n_dup_rows = int(hashes.duplicated(keep=False).sum())
    n_dup_groups = int((hashes.value_counts() > 1).sum())

    # Missingness table
    miss_rows = []
    for c in feats:
        mc = int(df[c].isna().sum())
        miss_rows.append(
            dict(
                feature=c,
                kind="categorical" if c in ds.cat_cols else "numeric",
                missing_count=mc,
                missing_pct=round(100.0 * mc / len(df), 3),
                n_unique=int(df[c].nunique(dropna=True)),
            )
        )
    miss_df = pd.DataFrame(miss_rows).sort_values("missing_pct", ascending=False)
    atomic_write_csv(miss_df, stage_dir / "missingness.csv")

    # Numeric summary stats
    num_stats = []
    for c in ds.num_cols:
        s = df[c].dropna()
        num_stats.append(
            dict(
                feature=c,
                mean=float(s.mean()),
                std=float(s.std()),
                min=float(s.min()),
                p25=float(s.quantile(0.25)),
                median=float(s.median()),
                p75=float(s.quantile(0.75)),
                max=float(s.max()),
                missing_pct=round(100.0 * df[c].isna().mean(), 3),
            )
        )
    atomic_write_csv(pd.DataFrame(num_stats), stage_dir / "numeric_summary.csv")

    # Target correlations (Pearson on numeric features; save top-20 correlation submatrix for heatmap)
    corrs = []
    y_f = y.astype(np.float64)
    for c in ds.num_cols:
        s = df[c].fillna(df[c].median()).to_numpy(dtype=np.float64)
        if np.std(s) > 1e-12:
            r = float(np.corrcoef(s, y_f)[0, 1])
        else:
            r = 0.0
        corrs.append(dict(feature=c, corr_with_target=r, abs_corr=abs(r)))
    corr_df = pd.DataFrame(corrs).sort_values("abs_corr", ascending=False)
    atomic_write_csv(corr_df, stage_dir / "target_correlations.csv")

    top_cols = list(corr_df.head(20)["feature"]) + [ds.target_col]
    sub_df = df[top_cols].copy()
    for c in top_cols[:-1]:
        sub_df[c] = sub_df[c].fillna(sub_df[c].median())
    corr_mat = sub_df.corr().fillna(0.0)
    corr_mat.index.name = "feature"
    atomic_write_csv(corr_mat.reset_index(), stage_dir / "top20_corr_matrix.csv")

    profile = dict(
        dataset_key=ds.spec.key,
        title=ds.spec.title,
        kaggle_url=ds.spec.kaggle_url,
        mode=cfg.mode,
        rows_used=int(len(df)),
        raw_rows=int(ds.raw_rows),
        n_features=int(len(feats)),
        n_numeric=int(len(ds.num_cols)),
        n_categorical=int(len(ds.cat_cols)),
        n_positive=int((y == 1).sum()),
        n_negative=int((y == 0).sum()),
        positive_rate=float(y.mean()),
        imbalance_ratio=round(float((y == 0).sum() / max(1, (y == 1).sum())), 2),
        missing_cells=int(ds.raw_missing_cells),
        missing_cell_pct=round(100.0 * ds.raw_missing_cells / max(1, len(df) * len(feats)), 3),
        cols_with_missing=int((miss_df["missing_count"] > 0).sum()),
        duplicate_feature_rows=n_dup_rows,
        duplicate_feature_groups=n_dup_groups,
        hardware=hw,
    )
    atomic_write_json(profile, stage_dir / "profile.json")
    mark_stage_done(stage_dir, dict(rows=len(df), pos_rate=round(float(y.mean()), 5)))


# =====================================================================================
# STAGE 2: LEAKAGE AUDIT (ROUND-1 BROAD 10-MODEL + 5-SPLIT CONTROLLED)
# =====================================================================================
def stage_leak_audit(ds: LoadedDataset, stage_dir: Path, cfg: RunConfig, hw: dict):
    stage_dir.mkdir(parents=True, exist_ok=True)
    df = ds.frame
    feats = ds.feature_cols
    y = df[ds.target_col].to_numpy()

    # 2A. Broad 10-classifier Round-1 audit (single 75/25 split, seed 42, leaky global ROS vs honest train-only ROS & real)
    broad_path = stage_dir / "broad_10model_leak.csv"
    if not broad_path.exists():
        # Leaky: fit preprocessor + ROS on FULL dataset BEFORE 75/25 split (exact paper anti-pattern!)
        pre_all = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(df[feats])
        X_all = pre_all.transform(df[feats])
        n_pos_all = int((y == 1).sum())
        n_neg_all = int((y == 0).sum())
        cap_all = _cap_added_count(n_neg_all, n_pos_all, cfg, ds.spec.max_synthetic_rows_full)
        target_pos_all = min(n_neg_all, n_pos_all + cap_all)
        X_ros_all, y_ros_all = RandomOverSampler(
            sampling_strategy={1: target_pos_all}, random_state=42
        ).fit_resample(X_all, y)
        Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(
            X_ros_all, y_ros_all, test_size=0.25, stratify=y_ros_all, random_state=42
        )

        # Honest: 75/25 split FIRST, fit preprocessor strictly on train, evaluate on untouched 25% real test
        idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.25, stratify=y, random_state=42)
        pre_tr = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(df.iloc[idx_tr][feats])
        Xh_tr = pre_tr.transform(df.iloc[idx_tr][feats])
        yh_tr = y[idx_tr]
        Xh_te = pre_tr.transform(df.iloc[idx_te][feats])
        yh_te = y[idx_te]
        n_pos_h = int((yh_tr == 1).sum())
        n_neg_h = int((yh_tr == 0).sum())
        cap_h = _cap_added_count(n_neg_h, n_pos_h, cfg, ds.spec.max_synthetic_rows_full)
        Xh_ros, yh_ros = RandomOverSampler(
            sampling_strategy={1: min(n_neg_h, n_pos_h + cap_h)}, random_state=42
        ).fit_resample(Xh_tr, yh_tr)

        broad_rows = []
        for mname, base_model in make_broad_leak_models(42, cfg, hw["n_jobs"]).items():
            # Leaky fit
            ml = clone(base_model).fit(Xl_tr, yl_tr)
            pl = ml.predict_proba(Xl_te)[:, 1]
            ml_m = compute_metrics(yl_te, pl, 0.50)

            # Honest baseline (real train)
            mh = clone(base_model).fit(Xh_tr, yh_tr)
            ph = mh.predict_proba(Xh_te)[:, 1]
            mh_m = compute_metrics(yh_te, ph, 0.50)

            # Honest ROS (train-only)
            mhr = clone(base_model).fit(Xh_ros, yh_ros)
            phr = mhr.predict_proba(Xh_te)[:, 1]
            mhr_m = compute_metrics(yh_te, phr, 0.50)

            broad_rows.append(
                dict(
                    model=mname,
                    leaky_ap=ml_m["average_precision"],
                    leaky_roc_auc=ml_m["roc_auc"],
                    leaky_f1_05=ml_m["f1"],
                    leaky_acc_05=ml_m["accuracy"],
                    honest_real_ap=mh_m["average_precision"],
                    honest_real_roc_auc=mh_m["roc_auc"],
                    honest_real_f1_05=mh_m["f1"],
                    honest_ros_ap=mhr_m["average_precision"],
                    honest_ros_roc_auc=mhr_m["roc_auc"],
                    honest_ros_f1_05=mhr_m["f1"],
                    f1_inflation_vs_honest_ros=ml_m["f1"] - mhr_m["f1"],
                    ap_inflation_vs_honest_ros=ml_m["average_precision"] - mhr_m["average_precision"],
                )
            )
            print(
                f"  [leak_audit/broad] {mname:22s} | leaky F1={ml_m['f1']:.3f} vs honest ROS F1={mhr_m['f1']:.3f} "
                f"(+{ml_m['f1'] - mhr_m['f1']:.3f})",
                flush=True,
            )
        atomic_write_csv(pd.DataFrame(broad_rows), broad_path)
        del X_all, X_ros_all, Xl_tr, Xl_te, Xh_tr, Xh_te, Xh_ros
        release_memory()

    # 2B. Controlled 5-split duplicate-safe leak audit (4 core models, validation-tuned cutoff)
    ctrl_path = stage_dir / "controlled_5split_leak.csv"
    if not ctrl_path.exists():
        # Fit leaky global preprocessor once outside the seed loop (identical across all seeds)
        pre_l = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(df[feats])
        X_full = pre_l.transform(df[feats])
        cap_f = _cap_added_count(int((y == 0).sum()), int((y == 1).sum()), cfg, ds.spec.max_synthetic_rows_full)

        rows = []
        for seed in cfg.seeds:
            (tr_df, va_df, te_df), _ = make_partitions(df, ds.target_col, seed)
            pre = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(tr_df[feats])
            X_tr, y_tr = pre.transform(tr_df[feats]), tr_df[ds.target_col].to_numpy()
            X_va, y_va = pre.transform(va_df[feats]), va_df[ds.target_col].to_numpy()
            X_te, y_te = pre.transform(te_df[feats]), te_df[ds.target_col].to_numpy()

            # Regime 1: Honest baseline (real train)
            rows += _eval_core_models(
                X_tr, y_tr, X_va, y_va, X_te, y_te, seed, cfg, hw["n_jobs"],
                dict(seed=seed, regime="honest_real"),
            )

            # Regime 2: Honest train-only ROS
            n_pos, n_neg = int((y_tr == 1).sum()), int((y_tr == 0).sum())
            cap = _cap_added_count(n_neg, n_pos, cfg, ds.spec.max_synthetic_rows_full)
            X_ros, y_ros = RandomOverSampler(
                sampling_strategy={1: min(n_neg, n_pos + cap)}, random_state=seed
            ).fit_resample(X_tr, y_tr)
            rows += _eval_core_models(
                X_ros, y_ros, X_va, y_va, X_te, y_te, seed, cfg, hw["n_jobs"],
                dict(seed=seed, regime="honest_ros_train_only"),
            )

            # Regime 3: Leaky global ROS before 60/20/20 split (identical preprocessor fit on full data)
            X_lf, y_lf = RandomOverSampler(
                sampling_strategy={1: min(int((y == 0).sum()), int((y == 1).sum()) + cap_f)}, random_state=seed
            ).fit_resample(X_full, y)
            X_ldev, X_lte, y_ldev, y_lte = train_test_split(X_lf, y_lf, test_size=0.20, stratify=y_lf, random_state=seed)
            X_ltr, X_lva, y_ltr, y_lva = train_test_split(
                X_ldev, y_ldev, test_size=0.25, stratify=y_ldev, random_state=seed + 1
            )
            rows += _eval_core_models(
                X_ltr, y_ltr, X_lva, y_lva, X_lte, y_lte, seed, cfg, hw["n_jobs"],
                dict(seed=seed, regime="leaky_ros_before_split"),
            )
            print(f"  [leak_audit/controlled] finished seed {seed}", flush=True)
            release_memory()
        del X_full
        release_memory()
        ctrl_df = pd.DataFrame(rows)
        atomic_write_csv(ctrl_df, ctrl_path)
        summ = (
            ctrl_df.groupby(["regime", "model"])[
                ["average_precision", "roc_auc", "f1_val_cutoff", "f1_05", "precision_val_cutoff", "recall_val_cutoff"]
            ]
            .agg(["mean", "std"])
        )
        summ.columns = ["_".join(c) for c in summ.columns]
        atomic_write_csv(summ.reset_index(), stage_dir / "controlled_5split_summary.csv")

    mark_stage_done(stage_dir, dict(seeds=list(cfg.seeds)))


# =====================================================================================
# STAGE 3: LEAK-FREE VS LEAKY THRESHOLD CURVES (FIXES FIGURE B5)
# =====================================================================================
def stage_threshold_cv(ds: LoadedDataset, stage_dir: Path, cfg: RunConfig, hw: dict):
    stage_dir.mkdir(parents=True, exist_ok=True)
    df = ds.frame
    feats = ds.feature_cols
    y = df[ds.target_col].to_numpy()
    thresholds = np.linspace(0.0, 0.99, 100)

    def _eval_curves(probs_list, y_list, regime: str, model_name: str):
        p_mat, r_mat, f_mat, q_mat, n_mat = [], [], [], [], []
        for yt, pr in zip(y_list, probs_list):
            fp, fr, ff, fq, fn = [], [], [], [], []
            for t in thresholds:
                pred = (pr >= t).astype(int)
                npos = int(pred.sum())
                fp.append(precision_score(yt, pred, zero_division=0) if npos > 0 else np.nan)
                fr.append(recall_score(yt, pred, zero_division=0))
                ff.append(f1_score(yt, pred, zero_division=0))
                fq.append(float(pred.mean()))
                fn.append(npos)
            p_mat.append(fp)
            r_mat.append(fr)
            f_mat.append(ff)
            q_mat.append(fq)
            n_mat.append(fn)
        pa, ra, fa, qa, na = (np.array(m, dtype=float) for m in (p_mat, r_mat, f_mat, q_mat, n_mat))
        out = []
        for i, t in enumerate(thresholds):
            out.append(
                dict(
                    regime=regime,
                    model=model_name,
                    threshold=round(float(t), 4),
                    precision_cond_mean=float(np.nanmean(pa[:, i])) if np.any(~np.isnan(pa[:, i])) else np.nan,
                    precision_zero_mean=float(np.mean(np.nan_to_num(pa[:, i], nan=0.0))),
                    precision_std=float(np.nanstd(pa[:, i])) if np.any(~np.isnan(pa[:, i])) else np.nan,
                    recall_mean=float(np.mean(ra[:, i])),
                    recall_std=float(np.std(ra[:, i])),
                    f1_mean=float(np.mean(fa[:, i])),
                    f1_std=float(np.std(fa[:, i])),
                    queue_rate_mean=float(np.mean(qa[:, i])),
                    n_pos_mean=float(np.mean(na[:, i])),
                    folds_with_preds=int(np.sum(~np.isnan(pa[:, i]))),
                )
            )
        return out

    all_rows = []
    # Cap rows for threshold CV only if huge (>120k) for SMOTE-NC speed while keeping real CV full
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=42)
    hgb_factory = lambda: lgb.LGBMClassifier(
        n_estimators=cfg.hgb_max_iter,
        learning_rate=0.07,
        num_leaves=31,
        n_jobs=hw["n_jobs"],
        verbose=-1,
        random_state=42,
    )

    # Regime A: Honest k-fold CV on untouched real data
    pa_l, ya_l = [], []
    for tr, te in cv.split(df[feats], y):
        pre = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(df.iloc[tr][feats])
        m = hgb_factory().fit(pre.transform(df.iloc[tr][feats]), y[tr])
        pa_l.append(m.predict_proba(pre.transform(df.iloc[te][feats]))[:, 1])
        ya_l.append(y[te])
    all_rows += _eval_curves(pa_l, ya_l, "honest_kfold_real", "LightGBM")
    print("  [threshold_cv] done honest_kfold_real", flush=True)

    # For SMOTE/SMOTENC regimes, only subsample when minority class exceeds 15,000 rows (e.g., AMEX 118k defaults)
    # so rare-positive datasets like creditcard_fraud (492 frauds) keep 100% of their rows.
    if int((y == 1).sum()) > 15_000 and len(df) > 60_000 and cfg.mode != "smoke":
        idx_sub, _ = train_test_split(np.arange(len(df)), train_size=60_000, stratify=y, random_state=42)
        sm_df = df.iloc[idx_sub].reset_index(drop=True)
    else:
        sm_df = df
    sm_y = sm_df[ds.target_col].to_numpy()
    sm_cap = min(cfg.max_gen_rows_cap or 80_000, 60_000)

    # Regime B: Honest SMOTE/SMOTE-NC strictly INSIDE each training fold (evaluated on real imbalanced validation fold)
    pb_l, yb_l = [], []
    for tr, te in cv.split(sm_df[feats], sm_y):
        Xtr_res, ytr_res = _resample_smote_or_smotenc(
            sm_df.iloc[tr][feats], sm_y[tr], list(ds.num_cols), list(ds.cat_cols), seed=42, max_added_rows=sm_cap
        )
        pre = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(sm_df.iloc[tr][feats])
        m = hgb_factory().fit(pre.transform(Xtr_res), ytr_res)
        pb_l.append(m.predict_proba(pre.transform(sm_df.iloc[te][feats]))[:, 1])
        yb_l.append(sm_y[te])
    all_rows += _eval_curves(pb_l, yb_l, "honest_kfold_smote_in_fold", "LightGBM")
    print("  [threshold_cv] done honest_kfold_smote_in_fold", flush=True)

    # Regime C: Diagnostic reproduction of leaky SMOTE-before-CV (the exact Figure B5 anti-pattern)
    X_res_all, y_res_all = _resample_smote_or_smotenc(
        sm_df[feats], sm_y, list(ds.num_cols), list(ds.cat_cols), seed=42, max_added_rows=sm_cap
    )
    pre_all = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(X_res_all)
    X_res_enc = pre_all.transform(X_res_all)
    pc_l, yc_l = [], []
    for tr, te in cv.split(X_res_enc, y_res_all):
        m = hgb_factory().fit(X_res_enc[tr], y_res_all[tr])
        pc_l.append(m.predict_proba(X_res_enc[te])[:, 1])
        yc_l.append(y_res_all[te])
    all_rows += _eval_curves(pc_l, yc_l, "leaky_kfold_smote_before_cv", "LightGBM")
    print("  [threshold_cv] done leaky_kfold_smote_before_cv", flush=True)

    # Regime D: Duplicate-safe multi-split untouched test curves (HistGB)
    pd_l, yd_l = [], []
    for sd in cfg.seeds:
        (tr_df, _, te_df), _ = make_partitions(df, ds.target_col, sd)
        pre = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(tr_df[feats])
        m = make_core_models(sd, cfg, hw["n_jobs"])["hist_gradient_boosting"]
        m.fit(pre.transform(tr_df[feats]), tr_df[ds.target_col].to_numpy())
        pd_l.append(m.predict_proba(pre.transform(te_df[feats]))[:, 1])
        yd_l.append(te_df[ds.target_col].to_numpy())
    all_rows += _eval_curves(pd_l, yd_l, "honest_multisplit_test", "HistGB")

    cdf = pd.DataFrame(all_rows)
    atomic_write_csv(cdf, stage_dir / "curves.csv")

    summ = []
    for (reg, mod), g in cdf.groupby(["regime", "model"]):
        best = g.loc[g["f1_mean"].idxmax()]
        summ.append(
            dict(
                regime=reg,
                model=mod,
                prec_at_0=round(float(g.iloc[0]["precision_zero_mean"]), 4),
                opt_t=float(best["threshold"]),
                opt_f1=round(float(best["f1_mean"]), 4),
                opt_prec=round(float(best["precision_zero_mean"]), 4),
                opt_rec=round(float(best["recall_mean"]), 4),
                f1_at_05=round(float(g.iloc[50]["f1_mean"]), 4),
                prec_cond_at_90=round(float(g.iloc[90]["precision_cond_mean"]), 4)
                if pd.notna(g.iloc[90]["precision_cond_mean"])
                else np.nan,
                queue_at_90=round(float(g.iloc[90]["queue_rate_mean"]), 5),
                prec_cond_at_95=round(float(g.iloc[95]["precision_cond_mean"]), 4)
                if pd.notna(g.iloc[95]["precision_cond_mean"])
                else np.nan,
                queue_at_95=round(float(g.iloc[95]["queue_rate_mean"]), 5),
            )
        )
    atomic_write_csv(pd.DataFrame(summ), stage_dir / "summary.csv")
    mark_stage_done(stage_dir, dict(cv_folds=cfg.cv_folds))


# =====================================================================================
# STAGE 4: EXPLAINABILITY (EXACT LightGBM TreeSHAP + PERMUTATION IMPORTANCE)
# =====================================================================================
def stage_explainability(ds: LoadedDataset, stage_dir: Path, cfg: RunConfig, hw: dict):
    stage_dir.mkdir(parents=True, exist_ok=True)
    df = ds.frame
    feats = ds.feature_cols
    seed = cfg.seeds[0]
    (tr_df, va_df, te_df), _ = make_partitions(df, ds.target_col, seed)

    # LightGBM native categorical handling keeps original feature names intact (no OHE fragmentation!)
    def _prep_lgb(frame: pd.DataFrame, cat_categories: dict | None = None):
        out = pd.DataFrame(index=frame.index)
        cats_out = {} if cat_categories is None else cat_categories
        for c in ds.num_cols:
            out[c] = pd.to_numeric(frame[c], errors="coerce").astype(np.float32)
        for c in ds.cat_cols:
            s = frame[c].where(frame[c].notna(), "__MISSING__").astype(str)
            if cat_categories is None:
                cats_out[c] = sorted(s.unique().tolist())
            out[c] = pd.Categorical(s, categories=cats_out[c])
        return out, cats_out

    X_tr, cat_cats = _prep_lgb(tr_df)
    X_te, _ = _prep_lgb(te_df, cat_cats)
    y_tr = tr_df[ds.target_col].to_numpy()
    y_te = te_df[ds.target_col].to_numpy()

    clf = lgb.LGBMClassifier(
        n_estimators=max(cfg.hgb_max_iter, 100),
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=hw["n_jobs"],
        verbose=-1,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr, categorical_feature=list(ds.cat_cols) if ds.cat_cols else "auto")
    te_prob = clf.predict_proba(X_te)[:, 1]
    te_ap = float(average_precision_score(y_te, te_prob))

    # Subsample test set (stratified) for fast exact TreeSHAP & permutation importance
    n_eval = min(len(X_te), cfg.perm_max_rows)
    if len(X_te) > n_eval:
        idx_eval, _ = train_test_split(np.arange(len(X_te)), train_size=n_eval, stratify=y_te, random_state=seed)
    else:
        idx_eval = np.arange(len(X_te))
    X_ev = X_te.iloc[idx_eval].reset_index(drop=True)
    y_ev = y_te[idx_eval]

    # Exact TreeSHAP via LightGBM pred_contrib=True (zero extra overhead, handles NaNs & native categoricals)
    n_shap = min(len(X_ev), 3000)
    contrib = clf.predict_proba(X_ev.iloc[:n_shap], pred_contrib=True)
    shap_vals = np.asarray(contrib)[:, :-1]  # last column is expected value bias
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    mean_signed_shap = shap_vals.mean(axis=0)
    shap_df = (
        pd.DataFrame(
            dict(
                feature=list(X_ev.columns),
                mean_abs_shap=mean_abs_shap,
                mean_signed_shap=mean_signed_shap,
            )
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    atomic_write_csv(shap_df, stage_dir / "shap_importance.csv")

    # Untouched-test Permutation Importance (AP drop)
    perm = permutation_importance(
        clf,
        X_ev,
        y_ev,
        scoring="average_precision",
        n_repeats=cfg.perm_repeats,
        random_state=seed,
        n_jobs=1,  # LightGBM itself is multi-threaded
    )
    perm_df = (
        pd.DataFrame(
            dict(
                feature=list(X_ev.columns),
                ap_drop_mean=perm.importances_mean,
                ap_drop_std=perm.importances_std,
            )
        )
        .sort_values("ap_drop_mean", ascending=False)
        .reset_index(drop=True)
    )
    atomic_write_csv(perm_df, stage_dir / "permutation_importance.csv")
    atomic_write_json(
        dict(seed=seed, lgb_test_ap=round(te_ap, 4), n_shap_rows=n_shap, n_perm_rows=len(X_ev), perm_repeats=cfg.perm_repeats),
        stage_dir / "explain_meta.json",
    )
    mark_stage_done(stage_dir, dict(lgb_test_ap=round(te_ap, 4)))


# =====================================================================================
# STAGE 5: CLASS-BALANCE CONTROLS (BASELINE vs CLASS_WEIGHT vs ROS vs SMOTE/SMOTE-NC)
# =====================================================================================
def stage_balance_control(ds: LoadedDataset, stage_dir: Path, cfg: RunConfig, hw: dict):
    stage_dir.mkdir(parents=True, exist_ok=True)
    df = ds.frame
    feats = ds.feature_cols
    all_rows = []

    for seed in cfg.seeds:
        seed_csv = stage_dir / f"seed_{seed}_balance.csv"
        if seed_csv.exists():
            all_rows.append(pd.read_csv(seed_csv))
            continue

        (tr_df, va_df, te_df), _ = make_partitions(df, ds.target_col, seed)
        pre = TabularPreprocessor(list(ds.num_cols), list(ds.cat_cols)).fit(tr_df[feats])
        X_tr, y_tr = pre.transform(tr_df[feats]), tr_df[ds.target_col].to_numpy()
        X_va, y_va = pre.transform(va_df[feats]), va_df[ds.target_col].to_numpy()
        X_te, y_te = pre.transform(te_df[feats]), te_df[ds.target_col].to_numpy()

        n_pos, n_neg = int((y_tr == 1).sum()), int((y_tr == 0).sum())
        cap = _cap_added_count(n_neg, n_pos, cfg, ds.spec.max_synthetic_rows_full)
        rows = []

        # 1. Baseline (unweighted real)
        rows += _eval_core_models(
            X_tr, y_tr, X_va, y_va, X_te, y_te, seed, cfg, hw["n_jobs"],
            dict(seed=seed, control="baseline_real"),
        )

        # 2. Class-weight='balanced' (zero synthetic rows)
        for mname, model in make_core_models(seed, cfg, hw["n_jobs"]).items():
            if hasattr(model, "set_params"):
                model.set_params(class_weight="balanced")
            t0 = time.time()
            model.fit(X_tr, y_tr)
            va_p = model.predict_proba(X_va)[:, 1]
            te_p = model.predict_proba(X_te)[:, 1]
            cutoff = select_validation_threshold(y_va, va_p)
            mv = compute_metrics(y_te, te_p, cutoff)
            m5 = compute_metrics(y_te, te_p, 0.50)
            rows.append(
                dict(
                    seed=seed, control="class_weight_balanced", model=mname, cutoff=cutoff,
                    fit_seconds=round(time.time() - t0, 2),
                    average_precision=mv["average_precision"], roc_auc=mv["roc_auc"],
                    f1_val_cutoff=mv["f1"], precision_val_cutoff=mv["precision"], recall_val_cutoff=mv["recall"],
                    accuracy_val_cutoff=mv["accuracy"], balanced_accuracy_val_cutoff=mv["balanced_accuracy"],
                    queue_rate_val_cutoff=mv["queue_rate"],
                    f1_05=m5["f1"], precision_05=m5["precision"], recall_05=m5["recall"],
                    accuracy_05=m5["accuracy"], balanced_accuracy_05=m5["balanced_accuracy"],
                )
            )

        # 3. Random Oversampling (train-only)
        X_ros, y_ros = RandomOverSampler(
            sampling_strategy={1: min(n_neg, n_pos + cap)}, random_state=seed
        ).fit_resample(X_tr, y_tr)
        rows += _eval_core_models(
            X_ros, y_ros, X_va, y_va, X_te, y_te, seed, cfg, hw["n_jobs"],
            dict(seed=seed, control="ros_train_only"),
        )

        # 4. SMOTE (pure-numeric) or SMOTE-NC (mixed) strictly train-only
        sm_label = "smotenc_train_only" if ds.cat_cols else "smote_train_only"
        Xtr_sm_df, ytr_sm = _resample_smote_or_smotenc(
            tr_df[feats], y_tr, list(ds.num_cols), list(ds.cat_cols), seed=seed, max_added_rows=cap
        )
        X_sm = pre.transform(Xtr_sm_df)
        rows += _eval_core_models(
            X_sm, ytr_sm, X_va, y_va, X_te, y_te, seed, cfg, hw["n_jobs"],
            dict(seed=seed, control=sm_label),
        )

        sdf = pd.DataFrame(rows)
        atomic_write_csv(sdf, seed_csv)
        all_rows.append(sdf)
        print(f"  [balance_control] finished seed {seed}", flush=True)
        release_memory()

    full = pd.concat(all_rows, ignore_index=True)
    atomic_write_csv(full, stage_dir / "all_balance_metrics.csv")
    summ = (
        full.groupby("control")[["average_precision", "roc_auc", "f1_val_cutoff", "f1_05", "recall_05", "precision_05"]]
        .agg(["mean", "std"])
    )
    summ.columns = ["_".join(c) for c in summ.columns]
    atomic_write_csv(summ.reset_index(), stage_dir / "balance_summary.csv")
    mark_stage_done(stage_dir, dict(seeds=list(cfg.seeds)))


# =====================================================================================
# STAGE 6: GENERATORS + 6-METRIC FIDELITY + CONTROLLED CTGAN SIZE SCALING
# =====================================================================================
NEURAL_SAVED_VARIANTS = {
    "diffusion_mlp_converged",
    "agss_diffusion_mlp_converged",
    "agss_interpolation",
    "ctgan_defaulters_qt",
    "tvae_defaulters",
}


def stage_generators(ds: LoadedDataset, stage_dir: Path, cfg: RunConfig, hw: dict):
    stage_dir.mkdir(parents=True, exist_ok=True)
    syn_dir = stage_dir / "synthetic_tables"
    syn_dir.mkdir(exist_ok=True)
    df = ds.frame
    feats = ds.feature_cols
    num_cols = list(ds.num_cols)
    cat_cols = list(ds.cat_cols)
    target = ds.target_col
    device = hw["device"]

    all_m, all_f = [], []
    for seed in cfg.seeds:
        m_csv = stage_dir / f"seed_{seed}_metrics.csv"
        f_csv = stage_dir / f"seed_{seed}_fidelity.csv"
        m_rows = pd.read_csv(m_csv).to_dict("records") if m_csv.exists() else []
        f_rows = pd.read_csv(f_csv).to_dict("records") if f_csv.exists() else []
        done_m = {r["variant"] for r in m_rows}
        done_f = {r["variant"] for r in f_rows}

        (tr_df, va_df, te_df), _ = make_partitions(df, target, seed)
        pre = TabularPreprocessor(num_cols, cat_cols).fit(tr_df[feats])
        X_tr, y_tr = pre.transform(tr_df[feats]), tr_df[target].to_numpy()
        X_va, y_va = pre.transform(va_df[feats]), va_df[target].to_numpy()
        X_te, y_te = pre.transform(te_df[feats]), te_df[target].to_numpy()

        # Impute minority training rows using the FULL training-split medians/categories
        # (matching TabularPreprocessor exactly so real and synthetic rows share one imputation space).
        schema_tr = GeneratorSchema().fit(tr_df[feats], num_cols, cat_cols, seed=seed)
        min_clean = schema_tr.impute_clean(tr_df[tr_df[target] == 1][feats]).reset_index(drop=True)
        min_raw = min_clean
        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        needed = _cap_added_count(n_neg, n_pos, cfg, ds.spec.max_synthetic_rows_full)

        def _save_progress():
            if m_rows:
                atomic_write_csv(pd.DataFrame(m_rows), m_csv)
            if f_rows:
                atomic_write_csv(pd.DataFrame(f_rows), f_csv)

        def _record_fidelity(variant: str, kind: str, syn_pos: pd.DataFrame, meta: dict):
            if variant in done_f:
                return
            fid = compute_fidelity(min_clean, syn_pos, num_cols, cat_cols, seed=seed, c2st_max_rows=cfg.c2st_max_rows)
            f_rows.append(dict(seed=seed, kind=kind, variant=variant, n_syn_eval=len(syn_pos), **fid, **meta))
            done_f.add(variant)
            print(
                f"  [gen seed={seed}] {variant:30s} | medKS={fid['median_ks_num']:.3f} | "
                f"clamp={fid['boundary_clamp_pct']:.3f} | corrErr={fid['corr_frob_err']:.2f} | C2ST={fid['c2st_auc']:.3f}",
                flush=True,
            )
            _save_progress()

        def _record_eval(variant: str, kind: str, syn_df: pd.DataFrame | None, syn_y: np.ndarray | None, extra: dict):
            if variant in done_m:
                return
            if syn_df is None or len(syn_df) == 0:
                X_aug, y_aug = X_tr, y_tr
                added = 0
            else:
                X_aug = np.vstack([X_tr, pre.transform(syn_df[feats])])
                y_aug = np.r_[y_tr, np.asarray(syn_y, dtype=np.int8)]
                added = len(syn_df)
            meta = dict(
                seed=seed,
                kind=kind,
                variant=variant,
                added_rows=added,
                train_pos_share=float(y_aug.mean()),
                **extra,
            )
            m_rows.extend(_eval_core_models(X_aug, y_aug, X_va, y_va, X_te, y_te, seed, cfg, hw["n_jobs"], meta))
            done_m.add(variant)
            if variant in NEURAL_SAVED_VARIANTS and syn_df is not None and len(syn_df) > 0:
                pq = syn_dir / f"seed_{seed}_{variant}.parquet"
                if not pq.exists():
                    save_df = syn_df[feats].copy()
                    save_df[target] = np.asarray(syn_y, dtype=np.int8)
                    tmp = pq.with_suffix(".parquet.tmp")
                    save_df.to_parquet(tmp, index=False)
                    tmp.replace(pq)
            _save_progress()

        # 6.0 Real baseline
        _record_eval("real", "baseline", None, None, {})

        # 6.1 AGSS DBSCAN discovery (validation-only quantile selection)
        need_agss = any(
            v not in done_m
            for v in ("agss_interpolation", "agss_diffusion_mlp_converged", "agss_diffusion_transformer")
        )
        agss_labels = agss_weights = agss_info = None
        if need_agss:
            try:
                (agss_labels, agss_weights, agss_info), agss_cands = select_agss_density(
                    min_clean, num_cols, cat_cols, needed, seed, pre, X_tr, y_tr, X_va, y_va
                )
                atomic_write_json(
                    dict(seed=seed, selected=agss_info, candidates=agss_cands),
                    stage_dir / f"seed_{seed}_agss_density.json",
                )
            except Exception as e:
                print(f"  [gen seed={seed}] AGSS discovery warning: {e}", flush=True)
                agss_labels = np.zeros(len(min_clean), dtype=int)
                agss_weights = np.array([1.0], dtype=float)
                agss_info = dict(n_clusters=1, noise_fraction=0.0)

        # 6.2 AGSS Interpolation
        if "agss_interpolation" not in done_m:
            try:
                syn = agss_interpolate(min_clean, num_cols, cat_cols, agss_labels, needed, seed)
                _record_fidelity("agss_interpolation", "agss_interp", syn, {})
                _record_eval("agss_interpolation", "agss_interp", syn, np.ones(len(syn), dtype=np.int8), {})
            except Exception as e:
                print(f"  [gen seed={seed}] agss_interpolation failed: {e}", flush=True)

        # 6.3 Converged TabDDPM-MLP (unconditional defaulters)
        if "diffusion_mlp_converged" not in done_m:
            try:
                syn, dinfo = train_and_sample_diffusion(
                    min_raw, num_cols, cat_cols, needed, seed, device,
                    backbone="mlp", epochs=cfg.diff_mlp_epochs, steps=cfg.diff_steps,
                    batch_size=cfg.diff_batch_size, lr=2e-3,
                )
                _record_fidelity("diffusion_mlp_converged", "diffusion_mlp", syn, dinfo)
                _record_eval("diffusion_mlp_converged", "diffusion_mlp", syn, np.ones(len(syn), dtype=np.int8), {})
            except Exception as e:
                print(f"  [gen seed={seed}] diffusion_mlp_converged failed: {e}\n{traceback.format_exc()}", flush=True)

        # 6.4 Converged AGSS + TabDDPM-MLP (DBSCAN-retained + cluster conditioned)
        if "agss_diffusion_mlp_converged" not in done_m:
            try:
                keep = agss_labels >= 0
                fit_sub = min_raw.iloc[keep].reset_index(drop=True) if keep.sum() >= 20 else min_raw
                fit_lbl = agss_labels[keep] if keep.sum() >= 20 else np.zeros(len(min_raw), dtype=int)
                fit_w = agss_weights if keep.sum() >= 20 else np.array([1.0])
                syn, dinfo = train_and_sample_diffusion(
                    fit_sub, num_cols, cat_cols, needed, seed + 17, device,
                    backbone="mlp", labels=fit_lbl, probabilities=fit_w,
                    epochs=cfg.diff_mlp_epochs, steps=cfg.diff_steps,
                    batch_size=cfg.diff_batch_size, lr=2e-3,
                )
                _record_fidelity("agss_diffusion_mlp_converged", "diffusion_mlp", syn, dinfo)
                _record_eval("agss_diffusion_mlp_converged", "diffusion_mlp", syn, np.ones(len(syn), dtype=np.int8), {})
            except Exception as e:
                print(f"  [gen seed={seed}] agss_diffusion_mlp_converged failed: {e}", flush=True)

        # 6.5 TabDDPM-Transformer (unconditional defaulters)
        if "diffusion_transformer" not in done_m:
            try:
                syn, dinfo = train_and_sample_diffusion(
                    min_raw, num_cols, cat_cols, needed, seed + 31, device,
                    backbone="transformer", epochs=cfg.diff_trf_epochs, steps=cfg.diff_steps,
                    batch_size=cfg.diff_batch_size, lr=1e-3,
                )
                _record_fidelity("diffusion_transformer", "diffusion_trf", syn, dinfo)
                _record_eval("diffusion_transformer", "diffusion_trf", syn, np.ones(len(syn), dtype=np.int8), {})
            except Exception as e:
                print(f"  [gen seed={seed}] diffusion_transformer failed: {e}", flush=True)

        # 6.6 AGSS + TabDDPM-Transformer
        if "agss_diffusion_transformer" not in done_m:
            try:
                keep = agss_labels >= 0
                fit_sub = min_raw.iloc[keep].reset_index(drop=True) if keep.sum() >= 20 else min_raw
                fit_lbl = agss_labels[keep] if keep.sum() >= 20 else np.zeros(len(min_raw), dtype=int)
                fit_w = agss_weights if keep.sum() >= 20 else np.array([1.0])
                syn, dinfo = train_and_sample_diffusion(
                    fit_sub, num_cols, cat_cols, needed, seed + 43, device,
                    backbone="transformer", labels=fit_lbl, probabilities=fit_w,
                    epochs=cfg.diff_trf_epochs, steps=cfg.diff_steps,
                    batch_size=cfg.diff_batch_size, lr=1e-3,
                )
                _record_fidelity("agss_diffusion_transformer", "diffusion_trf", syn, dinfo)
                _record_eval("agss_diffusion_transformer", "diffusion_trf", syn, np.ones(len(syn), dtype=np.int8), {})
            except Exception as e:
                print(f"  [gen seed={seed}] agss_diffusion_transformer failed: {e}", flush=True)

        # 6.7 TVAE (defaulters-only)
        if "tvae_defaulters" not in done_m:
            try:
                syn, tinfo = fit_sample_tvae_defaulters(
                    min_raw, num_cols, cat_cols, needed, seed, epochs=cfg.tvae_epochs
                )
                _record_fidelity("tvae_defaulters", "tvae", syn, tinfo)
                _record_eval("tvae_defaulters", "tvae", syn, np.ones(len(syn), dtype=np.int8), {})
            except Exception as e:
                print(f"  [gen seed={seed}] tvae_defaulters failed: {e}", flush=True)

        # 6.8 CTGAN (defaulters-only + QuantileTransformer preprocessing)
        if "ctgan_defaulters_qt" not in done_m:
            try:
                syn, cinfo = fit_sample_ctgan_defaulters(
                    min_raw, num_cols, cat_cols, needed, seed, epochs=cfg.ctgan_def_epochs, use_qt=True
                )
                _record_fidelity("ctgan_defaulters_qt", "ctgan_fixed", syn, cinfo)
                _record_eval("ctgan_defaulters_qt", "ctgan_fixed", syn, np.ones(len(syn), dtype=np.int8), {})
            except Exception as e:
                print(f"  [gen seed={seed}] ctgan_defaulters_qt failed: {e}", flush=True)

        # 6.9 CTGAN (defaulters-only raw)
        if "ctgan_defaulters_raw" not in done_m:
            try:
                syn, cinfo = fit_sample_ctgan_defaulters(
                    min_raw, num_cols, cat_cols, needed, seed + 5, epochs=cfg.ctgan_def_epochs, use_qt=False
                )
                _record_fidelity("ctgan_defaulters_raw", "ctgan_fixed", syn, cinfo)
                _record_eval("ctgan_defaulters_raw", "ctgan_fixed", syn, np.ones(len(syn), dtype=np.int8), {})
            except Exception as e:
                print(f"  [gen seed={seed}] ctgan_defaulters_raw failed: {e}", flush=True)

        # 6.10 All-rows CTGAN: pure rejection sampling (zero label corruption) + controlled size scaling
        need_rej = "ctgan_all_rejection" not in done_m
        size_variants = []
        if seed in cfg.size_seeds:
            for sz in cfg.ctgan_size_grid:
                lbl = f"{sz // 1000}k" if sz >= 1000 else str(sz)
                size_variants.append((sz, f"ctgan_size_uncond_{lbl}", f"ctgan_size_prior_{lbl}"))
        need_size = any(v1 not in done_m or v2 not in done_m for _, v1, v2 in size_variants)

        if need_rej or need_size:
            try:
                all_ctgan, all_schema, ainfo = fit_all_rows_ctgan(
                    tr_df, num_cols, cat_cols, target, seed,
                    epochs=cfg.ctgan_all_epochs, max_fit_rows=cfg.ctgan_all_max_fit_rows,
                )
                if need_rej:
                    syn_rej, acc_rate = sample_ctgan_rejection(all_ctgan, all_schema, target, needed)
                    if len(syn_rej) > 0:
                        _record_fidelity(
                            "ctgan_all_rejection", "ctgan_fixed", syn_rej,
                            dict(**ainfo, rejection_accept_rate=round(acc_rate, 4)),
                        )
                        _record_eval(
                            "ctgan_all_rejection", "ctgan_fixed", syn_rej,
                            np.ones(len(syn_rej), dtype=np.int8),
                            dict(rejection_accept_rate=round(acc_rate, 4)),
                        )

                if need_size:
                    max_sz = max(cfg.ctgan_size_grid)
                    pool_raw = all_ctgan.sample(int(max_sz * 1.4))
                    pool_y = pd.to_numeric(pool_raw[target], errors="coerce").fillna(0).round().astype(int).to_numpy()
                    pool_x = pd.DataFrame(index=pool_raw.index)
                    for i, c in enumerate(all_schema.num):
                        s = pd.to_numeric(pool_raw[c], errors="coerce").fillna(all_schema.medians[i])
                        s = s.clip(all_schema.bounds[0][i], all_schema.bounds[1][i])
                        if c in all_schema.integer_numeric:
                            s = np.rint(s)
                        pool_x[c] = s.astype(np.float32)
                    for i, c in enumerate(all_schema.cat):
                        valid = set(all_schema.values[i])
                        pool_x[c] = pool_raw[c].astype(str).where(pool_raw[c].astype(str).isin(valid), all_schema.values[i][0])
                    pool_x = pool_x[feats]
                    real_prior = float(y_tr.mean())
                    rng = np.random.default_rng(seed + 77)
                    pos_idx = np.flatnonzero(pool_y == 1)
                    neg_idx = np.flatnonzero(pool_y == 0)

                    for sz, v_unc, v_pri in size_variants:
                        if v_unc not in done_m:
                            u_x = pool_x.iloc[:sz].reset_index(drop=True)
                            u_y = pool_y[:sz]
                            u_pos = u_x[u_y == 1]
                            if len(u_pos) >= 20:
                                _record_fidelity(v_unc, "ctgan_size_uncond", u_pos, dict(gen_pos_share=round(float(u_y.mean()), 4)))
                            _record_eval(
                                v_unc, "ctgan_size_uncond", u_x, u_y,
                                dict(gen_pos_share=round(float(u_y.mean()), 4)),
                            )
                        if v_pri not in done_m and len(pos_idx) > 0 and len(neg_idx) > 0:
                            n_p = max(1, int(round(sz * real_prior)))
                            n_n = max(1, sz - n_p)
                            p_pick = rng.choice(pos_idx, size=n_p, replace=(len(pos_idx) < n_p))
                            n_pick = rng.choice(neg_idx, size=n_n, replace=(len(neg_idx) < n_n))
                            pick = np.concatenate([p_pick, n_pick])
                            rng.shuffle(pick)
                            pm_x = pool_x.iloc[pick].reset_index(drop=True)
                            pm_y = pool_y[pick]
                            pm_pos = pm_x[pm_y == 1]
                            if len(pm_pos) >= 20:
                                _record_fidelity(v_pri, "ctgan_size_prior", pm_pos, dict(gen_pos_share=round(float(pm_y.mean()), 4)))
                            _record_eval(
                                v_pri, "ctgan_size_prior", pm_x, pm_y,
                                dict(gen_pos_share=round(float(pm_y.mean()), 4)),
                            )
                del all_ctgan
                release_memory()
            except Exception as e:
                print(f"  [gen seed={seed}] all-rows CTGAN failed: {e}", flush=True)

        all_m.append(pd.DataFrame(m_rows))
        all_f.append(pd.DataFrame(f_rows))
        print(f"  [generators] finished seed {seed}", flush=True)
        release_memory()

    full_m = pd.concat([d for d in all_m if len(d)], ignore_index=True)
    full_f = pd.concat([d for d in all_f if len(d)], ignore_index=True)
    atomic_write_csv(full_m, stage_dir / "all_generator_metrics.csv")
    atomic_write_csv(full_f, stage_dir / "all_generator_fidelity.csv")

    # Aggregated summaries
    if len(full_f):
        fs = (
            full_f.groupby(["kind", "variant"])[
                ["median_ks_num", "max_ks_num", "median_tvd_cat", "boundary_clamp_pct", "corr_frob_err", "c2st_auc"]
            ]
            .mean()
            .reset_index()
            .sort_values("median_ks_num")
        )
        atomic_write_csv(fs, stage_dir / "fidelity_summary.csv")

    if len(full_m):
        dsumm = (
            full_m.groupby(["kind", "variant"])
            .agg(
                added_rows=("added_rows", "mean"),
                train_pos_share=("train_pos_share", "mean"),
                ap_mean=("average_precision", "mean"),
                ap_std=("average_precision", "std"),
                roc_auc_mean=("roc_auc", "mean"),
                f1_val_mean=("f1_val_cutoff", "mean"),
                prec_val_mean=("precision_val_cutoff", "mean"),
                rec_val_mean=("recall_val_cutoff", "mean"),
                f1_05_mean=("f1_05", "mean"),
                rec_05_mean=("recall_05", "mean"),
                prec_05_mean=("precision_05", "mean"),
            )
            .reset_index()
            .sort_values("ap_mean", ascending=False)
        )
        atomic_write_csv(dsumm, stage_dir / "downstream_summary.csv")

        # Paired AP difference vs real baseline per (seed, model)
        base = full_m[full_m["variant"] == "real"][["seed", "model", "average_precision"]].rename(
            columns={"average_precision": "real_ap"}
        )
        paired = full_m.merge(base, on=["seed", "model"], how="left")
        paired["delta_ap"] = paired["average_precision"] - paired["real_ap"]
        psumm = (
            paired.groupby(["kind", "variant"])["delta_ap"]
            .agg(delta_ap_mean="mean", delta_ap_std="std")
            .reset_index()
            .sort_values("delta_ap_mean", ascending=False)
        )
        atomic_write_csv(psumm, stage_dir / "paired_delta_ap.csv")

        piv = full_m.pivot_table(index="variant", columns="model", values="average_precision", aggfunc="mean").reset_index()
        atomic_write_csv(piv, stage_dir / "ap_by_classifier.csv")

    mark_stage_done(stage_dir, dict(seeds=list(cfg.seeds), variants=int(full_m["variant"].nunique())))


# =====================================================================================
# STAGE 7: NEURAL CLASSIFIERS (MLP + TABULAR TRANSFORMER) + LR x BATCH TUNING
# =====================================================================================
def stage_neural(ds: LoadedDataset, stage_dir: Path, gen_dir: Path, cfg: RunConfig, hw: dict):
    stage_dir.mkdir(parents=True, exist_ok=True)
    df = ds.frame
    feats = ds.feature_cols
    num_cols = list(ds.num_cols)
    cat_cols = list(ds.cat_cols)
    target = ds.target_col
    device = hw["device"]

    models_to_run = DL_MODELS if cfg.run_transformer_classifier else ("mlp_classifier",)
    syn_dir = gen_dir / "synthetic_tables"

    # 7A. Split-101 lr x batch tuning grid on untouched real split
    tune_csv = stage_dir / "neural_tuning_grid.csv"
    best_hp: dict[str, tuple[float, int]] = {m: (1e-3, cfg.neural_batch_size) for m in models_to_run}
    if cfg.run_neural_tuning:
        tune_rows = pd.read_csv(tune_csv).to_dict("records") if tune_csv.exists() else []
        done_t = {(r["model"], float(r["lr"]), int(r["batch_size"])) for r in tune_rows}
        seed0 = cfg.seeds[0]
        (tr_df, va_df, te_df), _ = make_partitions(df, target, seed0)
        pre = TabularPreprocessor(num_cols, cat_cols).fit(tr_df[feats])
        X_tr, y_tr = pre.transform(tr_df[feats]), tr_df[target].to_numpy()
        X_va, y_va = pre.transform(va_df[feats]), va_df[target].to_numpy()
        X_te, y_te = pre.transform(te_df[feats]), te_df[target].to_numpy()

        for mname in models_to_run:
            for lr in cfg.neural_tune_lrs:
                for bs in cfg.neural_tune_batches:
                    eff_bs = min(bs, max(32, len(X_tr) // 4))
                    if (mname, float(lr), int(eff_bs)) in done_t:
                        continue
                    res = fit_neural_classifier(
                        mname, X_tr, y_tr, X_va, y_va, X_te, y_te, seed=seed0, device=device,
                        lr=lr, batch_size=bs, epochs=cfg.neural_epochs, patience=cfg.neural_patience,
                    )
                    res["seed"] = seed0
                    tune_rows.append(res)
                    done_t.add((mname, float(lr), int(eff_bs)))
                    atomic_write_csv(pd.DataFrame(tune_rows), tune_csv)
                    print(
                        f"  [neural/tune] {mname:22s} lr={lr:.0e} bs={bs:4d} | valAP={res['best_val_ap']:.4f} testAP={res['average_precision']:.4f}",
                        flush=True,
                    )
        tdf = pd.DataFrame(tune_rows)
        for mname in models_to_run:
            sub = tdf[tdf["model"] == mname]
            if len(sub):
                top = sub.loc[sub["best_val_ap"].idxmax()]
                best_hp[mname] = (float(top["lr"]), int(top["batch_size"]))

    # 7B. Full multi-split neural benchmark across Real + saved generated tables
    res_csv = stage_dir / "neural_metrics.csv"
    rows = pd.read_csv(res_csv).to_dict("records") if res_csv.exists() else []
    done_jobs = {(int(r["seed"]), r["variant"], r["model"]) for r in rows}

    variants = ["real"] + sorted(NEURAL_SAVED_VARIANTS)
    for seed in cfg.seeds:
        (tr_df, va_df, te_df), _ = make_partitions(df, target, seed)
        pre = TabularPreprocessor(num_cols, cat_cols).fit(tr_df[feats])
        X_tr, y_tr = pre.transform(tr_df[feats]), tr_df[target].to_numpy()
        X_va, y_va = pre.transform(va_df[feats]), va_df[target].to_numpy()
        X_te, y_te = pre.transform(te_df[feats]), te_df[target].to_numpy()

        for var in variants:
            if var == "real":
                X_aug, y_aug = X_tr, y_tr
            else:
                pq = syn_dir / f"seed_{seed}_{var}.parquet"
                if not pq.exists():
                    continue
                syn = pd.read_parquet(pq)
                X_aug = np.vstack([X_tr, pre.transform(syn[feats])])
                y_aug = np.r_[y_tr, syn[target].to_numpy().astype(np.int8)]

            for mname in models_to_run:
                if (seed, var, mname) in done_jobs:
                    continue
                lr, bs = best_hp[mname]
                res = fit_neural_classifier(
                    mname, X_aug, y_aug, X_va, y_va, X_te, y_te, seed=seed, device=device,
                    lr=lr, batch_size=bs, epochs=cfg.neural_epochs, patience=cfg.neural_patience,
                )
                res["seed"] = seed
                res["variant"] = var
                rows.append(res)
                done_jobs.add((seed, var, mname))
                atomic_write_csv(pd.DataFrame(rows), res_csv)
                print(
                    f"  [neural seed={seed}] {var:30s} / {mname:22s} | AP={res['average_precision']:.4f} F1={res['f1_val_cutoff']:.4f}",
                    flush=True,
                )
        release_memory()

    ndf = pd.DataFrame(rows)
    if len(ndf):
        ns = (
            ndf.groupby(["variant", "model"])[
                ["average_precision", "roc_auc", "f1_val_cutoff", "f1_05", "precision_val_cutoff", "recall_val_cutoff"]
            ]
            .agg(["mean", "std"])
        )
        ns.columns = ["_".join(c) for c in ns.columns]
        atomic_write_csv(ns.reset_index().sort_values(["model", "average_precision_mean"], ascending=[True, False]), stage_dir / "neural_summary.csv")
    mark_stage_done(stage_dir, dict(seeds=list(cfg.seeds), jobs=len(rows)))


# =====================================================================================
# STAGE DISPATCHER
# =====================================================================================
def run_stage(
    dataset_key: str,
    stage_name: str,
    data_dir: Path,
    results_dir: Path,
    reports_dir: Path,
    cfg: RunConfig,
    prefer_device: str = "auto",
    force: bool = False,
):
    ds_results = results_dir / dataset_key
    stage_dir = ds_results / stage_name
    if not force and is_stage_done(stage_dir):
        print(f"[{dataset_key}:{stage_name}] already complete (.done.json), skipping.", flush=True)
        return

    hw = detect_hardware(prefer_device)
    t0 = time.time()
    print(
        f"\n================ [{dataset_key}] STAGE: {stage_name} | mode={cfg.mode} | device={hw['device_str']} | n_jobs={hw['n_jobs']} ================",
        flush=True,
    )

    if stage_name == "report":
        from .figures import generate_all_figures
        from .report import build_dataset_pdf

        fig_dir = ds_results / "figures"
        generate_all_figures(dataset_key, ds_results, fig_dir)
        pdf_path = reports_dir / DATASET_SPECS[dataset_key].pdf_filename
        build_dataset_pdf(dataset_key, ds_results, fig_dir, pdf_path, cfg)
        mark_stage_done(stage_dir, dict(pdf=str(pdf_path), elapsed_sec=round(time.time() - t0, 2)))
        print(f"[{dataset_key}:report] generated {pdf_path} in {time.time() - t0:.1f}s", flush=True)
        return

    ds = load_dataset(dataset_key, data_dir, max_rows=cfg.max_dataset_rows, seed=42)

    if stage_name == "eda":
        stage_eda(ds, stage_dir, cfg, hw)
    elif stage_name == "leak_audit":
        stage_leak_audit(ds, stage_dir, cfg, hw)
    elif stage_name == "threshold_cv":
        stage_threshold_cv(ds, stage_dir, cfg, hw)
    elif stage_name == "explainability":
        stage_explainability(ds, stage_dir, cfg, hw)
    elif stage_name == "balance_control":
        stage_balance_control(ds, stage_dir, cfg, hw)
    elif stage_name == "generators":
        stage_generators(ds, stage_dir, cfg, hw)
    elif stage_name == "neural":
        stage_neural(ds, stage_dir, ds_results / "generators", cfg, hw)
    else:
        raise ValueError(f"Unknown stage: {stage_name}")

    print(f"[{dataset_key}:{stage_name}] completed in {(time.time() - t0) / 60.0:.2f} min", flush=True)
    release_memory()
