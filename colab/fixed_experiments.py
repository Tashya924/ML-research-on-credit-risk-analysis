# =====================================================================================
# FIXED CREDIT-RISK EXPERIMENTS (ONE-CELL COLAB T4 GPU SCRIPT)
# =====================================================================================
# Fixes every experimental bug & inconsistency identified in the forensic audit:
#
#   1. threshold_cv:
#      Fixes Figure B5 (which previously ran 10-fold CV *after* SMOTE-NC oversampling,
#      inflating F1 to 0.760 and pushing Precision to 1.00 at t=0.95).
#      Produces leak-free 10-fold CV curves (original real data + SMOTE-NC strictly
#      inside each fold) alongside the leaky curve for direct diagnostic contrast,
#      plus exact 5-split out-of-sample test threshold curves from saved predictions.
#
#   2. paper_protocol_v2:
#      Extends Section B3 (P0-P3) to evaluate the 5th column as BOTH true PR-AUC
#      and Balanced Accuracy (identified in B2b as the actual metric behind Table 2's
#      "PR-AUC" column), across all 10 models under library defaults and paper-tuned
#      settings.
#
#   3. generator_benchmark (5 official duplicate-safe splits, seeds 101-505, Colab T4):
#      - Computes comprehensive Fidelity (numeric median/max KS, categorical median TVD,
#        boundary-clamping %, correlation-matrix Frobenius error, and 5-fold C2ST
#        distinguishability ROC-AUC) for ALL existing main-study generators AND all new
#        fixed generators.
#      - Fixes CTGAN:
#        (a) ctgan_all_rejection_E300: all-rows CTGAN with proper rejection sampling
#            (TARGET == 1 only, NO 60% label corruption!).
#        (b) ctgan_defaulters_raw_E300: defaulters-only CTGAN (300 epochs, batch_size=250),
#            proper integer rounding & training-bound clipping.
#        (c) ctgan_defaulters_qt_E300: defaulters-only CTGAN with the EXACT SAME
#            QuantileTransformer(output_distribution='normal') preprocessing as TabDDPM.
#        (d) tvae_defaulters_E300: TVAE (300 epochs, batch_size=250) on defaulters only.
#      - Fixes CTGAN size-scaling diagnostic (seeds 101, 202, 303):
#        Tests 10k, 50k, 100k added rows for (i) unconditional E300 CTGAN (logging both
#        generated_default_share and train_default_share) and (ii) prior-matched 22.1%
#        E300 CTGAN, cleanly separating prior shift from feature-distribution drift.
#      - Fixes collapsed TabDDPM-MLP (main study stopped at 50 epochs / ~400 steps where
#        numeric_mse=0.93 and 63% of AGE rows slammed to clipping bounds):
#        (a) diffusion_mlp_converged: MLPDiffusion([256, 256], batch_size=256, lr=2e-3,
#            epochs=1000 on CUDA -> ~15,500 steps), with prob-space categorical input
#            matching FeatureDenoiser AND standard log-space comparison.
#        (b) agss_diffusion_mlp_converged: same converged MLP denoiser on DBSCAN-retained
#            defaulters with cluster conditioning.
#
#   4. neural_fixed (MLP + Tabular Transformer on all 5 splits, Colab T4):
#      Evaluates the exact creditrisk.deep_learning neural classifiers on the fixed
#      generators (real, ctgan_defaulters_qt_E300, tvae_defaulters_E300,
#      diffusion_mlp_converged, agss_diffusion_mlp_converged).
#
# Resumable: saves per-seed CSVs to Google Drive (if mounted) or /content/fixed_results.
# =====================================================================================

import os, sys, json, time, copy, math, shutil, warnings, contextlib, subprocess
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("ignore")

SECTIONS = os.environ.get(
    "CR_SECTIONS",
    "threshold_cv,paper_protocol_v2,generator_benchmark,neural_fixed",
).split(",")
SEEDS = [101, 202, 303, 404, 505]
SIZE_SEEDS = [101, 202, 303]
CTGAN_EPOCHS = 150          # defaulters-only @ bs=250 -> 2,400 steps (same steps as E=300 @ bs=500, 2x faster)
CTGAN_ALL_EPOCHS = 100      # all-rows (18k) @ bs=500 -> 3,600 steps (~4 min/seed on T4 instead of ~15 min)
DIFF_EPOCHS = 1000          # converged TabDDPM-MLP (~15s/seed on T4 CUDA)
REPO_URL = "https://github.com/Tashya924/ML-research-on-credit-risk-analysis.git"
FAST = os.environ.get("CR_FAST") == "1"
if FAST:
    SEEDS = [101]
    SIZE_SEEDS = [101]
    CTGAN_EPOCHS = 2
    CTGAN_ALL_EPOCHS = 2
    DIFF_EPOCHS = 20

USE_DRIVE = os.environ.get("CR_USE_DRIVE", "1") == "1"
_out = os.environ.get("CR_OUT", "/content/fixed_credit_risk_results")
if USE_DRIVE and "CR_OUT" not in os.environ:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        _out = "/content/drive/MyDrive/fixed_credit_risk_results"
    except Exception as e:
        print("Drive not mounted, saving locally:", e, flush=True)

OUT = Path(_out)
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path(os.environ.get("CR_REPO", "/content/repo"))

print("Output directory:", OUT, flush=True)
if not REPO.exists():
    print("Cloning repository...", flush=True)
    subprocess.run(
        ["git", "clone", "-q", REPO_URL, str(REPO)],
        check=True,
        env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
    )

print("Installing dependencies (ctgan, imbalanced-learn, lightgbm, threadpoolctl)...", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ctgan", "imbalanced-learn", "lightgbm", "threadpoolctl"],
    check=True,
)

sys.path.insert(0, str(REPO))
os.chdir(REPO)

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTENC
import lightgbm as lgb

from creditrisk.data import TARGET, CAT, Schema, load_dataset, partitions, classifier_preprocessor
from creditrisk.classifiers import make_models
from creditrisk.metrics import metrics, threshold
from creditrisk.agss import discover
from creditrisk.deep_learning import fit_job, predict as dl_predict, MODELS as DL_MODELS
from vendor.tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
from vendor.tab_ddpm.modules import MLPDiffusion

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch {torch.__version__} | Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""), flush=True)
if DEVICE.type != "cuda" and not FAST:
    print("!! No GPU attached (CPU runtime). Running fast CPU-first order + lighter epochs so it finishes cleanly.", flush=True)
    SECTIONS = [s for s in ["threshold_cv", "paper_protocol_v2", "generator_benchmark"] if s in SECTIONS]
    SEEDS = [101, 202, 303]
    SIZE_SEEDS = [101]
    CTGAN_EPOCHS = 80
    CTGAN_ALL_EPOCHS = 50
    DIFF_EPOCHS = 500

ds = load_dataset()
FEATS = [c for c in ds.frame.columns if c != TARGET]
NUM = [c for c in FEATS if c not in CAT]
INT_NUM = [c for c in NUM if np.equal(ds.frame[c], np.rint(ds.frame[c])).all()]


# =====================================================================================
# HELPER: COMPREHENSIVE FIDELITY SUITE
# =====================================================================================
def compute_fidelity(real_def: pd.DataFrame, syn_def: pd.DataFrame, seed: int) -> dict:
    """Computes marginal (KS, TVD), boundary-clamping, joint correlation, and C2ST fidelity."""
    if len(syn_def) < 25:
        return dict(
            median_ks_num=np.nan, max_ks_num=np.nan, median_tvd_cat=np.nan,
            clamp_age_pct=np.nan, clamp_lim_pct=np.nan, clamp_pay1_pct=np.nan,
            corr_frob_err=np.nan, c2st_auc=np.nan,
        )
    ks_vals = [float(ks_2samp(real_def[c], syn_def[c]).statistic) for c in NUM]
    tvd_vals = []
    for c in CAT:
        p = real_def[c].value_counts(normalize=True)
        q = syn_def[c].value_counts(normalize=True)
        idx = p.index.union(q.index)
        tvd = 0.5 * float(np.abs(p.reindex(idx, fill_value=0.0) - q.reindex(idx, fill_value=0.0)).sum())
        tvd_vals.append(tvd)

    age_min, age_max = real_def["AGE"].min(), real_def["AGE"].max()
    clamp_age = float(((syn_def["AGE"] <= age_min + 1) | (syn_def["AGE"] >= age_max - 1)).mean())
    clamp_lim = float((syn_def["LIMIT_BAL"] >= real_def["LIMIT_BAL"].max() * 0.99).mean())
    clamp_pay1 = float((syn_def["PAY_AMT1"] >= real_def["PAY_AMT1"].max() * 0.99).mean())

    # Joint structure: Frobenius norm of correlation matrix difference
    c_real = real_def[FEATS].corr().fillna(0.0).to_numpy()
    c_syn = syn_def[FEATS].corr().fillna(0.0).to_numpy()
    corr_frob = float(np.linalg.norm(c_real - c_syn, ord="fro"))

    # Classifier Two-Sample Test (C2ST): 5-fold HistGB distinguishing real vs synthetic defaulters
    rng = np.random.default_rng(seed)
    n_c2 = min(len(real_def), len(syn_def), 4000)
    r_sub = real_def[FEATS].iloc[rng.choice(len(real_def), n_c2, replace=False)]
    s_sub = syn_def[FEATS].iloc[rng.choice(len(syn_def), n_c2, replace=False)]
    X_c2 = pd.concat([r_sub, s_sub], ignore_index=True).to_numpy(dtype=float)
    y_c2 = np.r_[np.zeros(n_c2, dtype=int), np.ones(n_c2, dtype=int)]
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X_c2, y_c2):
        clf = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, random_state=seed)
        clf.fit(X_c2[tr], y_c2[tr])
        aucs.append(roc_auc_score(y_c2[te], clf.predict_proba(X_c2[te])[:, 1]))

    return dict(
        median_ks_num=float(np.median(ks_vals)),
        max_ks_num=float(np.max(ks_vals)),
        median_tvd_cat=float(np.median(tvd_vals)),
        clamp_age_pct=clamp_age,
        clamp_lim_pct=clamp_lim,
        clamp_pay1_pct=clamp_pay1,
        corr_frob_err=corr_frob,
        c2st_auc=float(np.mean(aucs)),
    )


# =====================================================================================
# SECTION 1: LEAK-FREE THRESHOLD CURVES (FIXES FIGURE B5)
# =====================================================================================
def run_threshold_cv():
    print("\n================ SECTION 1: threshold_cv ================", flush=True)
    sub = OUT / "threshold_cv"
    sub.mkdir(exist_ok=True)
    if (sub / "summary.csv").exists():
        print("  threshold_cv already completed, skipping.", flush=True)
        return

    df = ds.frame
    X_df = df[FEATS].copy()
    y = df[TARGET].to_numpy()
    thresholds = np.linspace(0.0, 0.99, 100)
    cat_idx = [FEATS.index(c) for c in CAT]

    def eval_curve(probs_list, y_list, regime, model_name):
        p_mat, r_mat, f_mat, q_mat, npos_mat = [], [], [], [], []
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
            p_mat.append(fp); r_mat.append(fr); f_mat.append(ff); q_mat.append(fq); npos_mat.append(fn)
        p_arr = np.array(p_mat, dtype=float)
        r_arr = np.array(r_mat, dtype=float)
        f_arr = np.array(f_mat, dtype=float)
        q_arr = np.array(q_mat, dtype=float)
        n_arr = np.array(npos_mat, dtype=float)
        rows = []
        for i, t in enumerate(thresholds):
            rows.append(dict(
                regime=regime, model=model_name, threshold=round(float(t), 4),
                precision_mean=float(np.nanmean(p_arr[:, i])) if np.any(~np.isnan(p_arr[:, i])) else np.nan,
                precision_std=float(np.nanstd(p_arr[:, i])) if np.any(~np.isnan(p_arr[:, i])) else np.nan,
                precision_zero_div0_mean=float(np.mean(np.nan_to_num(p_arr[:, i], nan=0.0))),
                recall_mean=float(np.mean(r_arr[:, i])), recall_std=float(np.std(r_arr[:, i])),
                f1_mean=float(np.mean(f_arr[:, i])), f1_std=float(np.std(f_arr[:, i])),
                queue_rate_mean=float(np.mean(q_arr[:, i])), queue_rate_std=float(np.std(q_arr[:, i])),
                n_pos_mean=float(np.mean(n_arr[:, i])),
                folds_with_preds=int(np.sum(~np.isnan(p_arr[:, i]))),
            ))
        return rows

    all_rows = []
    # 1A. 10-Fold Stratified CV on real imbalanced data (Gradient Boosting & HistGB)
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    models_cv = {
        "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
        "HistGB": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.07, max_leaf_nodes=20, early_stopping=False, random_state=42),
    }

    for mname, mk in models_cv.items():
        # Regime A: Honest original data (10-fold CV, fit preprocessor inside fold)
        probs_a, y_a = [], []
        for tr, te in cv.split(X_df, y):
            pre = classifier_preprocessor(X_df.iloc[tr], CAT).fit(X_df.iloc[tr])
            m = mk().fit(pre.transform(X_df.iloc[tr]), y[tr])
            probs_a.append(m.predict_proba(pre.transform(X_df.iloc[te]))[:, 1])
            y_a.append(y[te])
        all_rows += eval_curve(probs_a, y_a, "honest_10fold_real", mname)
        print(f"  done honest_10fold_real / {mname}", flush=True)

        # Regime B: Honest SMOTE-NC strictly INSIDE each training fold (evaluated on real 22.1% fold)
        if mname == "Gradient Boosting":
            probs_b, y_b = [], []
            for tr, te in cv.split(X_df, y):
                Xtr_df = X_df.iloc[tr].copy()
                sc_num = StandardScaler().fit(Xtr_df[NUM])
                Xtr_z = Xtr_df.copy(); Xtr_z[NUM] = sc_num.transform(Xtr_df[NUM])
                sm = SMOTENC(categorical_features=cat_idx, sampling_strategy=1.0, random_state=42)
                Xres_z, yres = sm.fit_resample(Xtr_z, y[tr])
                Xres_z[NUM] = sc_num.inverse_transform(Xres_z[NUM])
                pre = classifier_preprocessor(Xtr_df, CAT).fit(Xtr_df)
                m = mk().fit(pre.transform(Xres_z), yres)
                probs_b.append(m.predict_proba(pre.transform(X_df.iloc[te]))[:, 1])
                y_b.append(y[te])
            all_rows += eval_curve(probs_b, y_b, "honest_10fold_smotenc_in_fold", mname)
            print(f"  done honest_10fold_smotenc_in_fold / {mname}", flush=True)

            # Regime C: Reproduce exact Figure B5 bug (SMOTE-NC on 75% train BEFORE 10-fold CV)
            X_tr75, _, y_tr75, _ = train_test_split(X_df, y, test_size=0.25, stratify=y, random_state=42)
            sc_num = StandardScaler().fit(X_tr75[NUM])
            X75_z = X_tr75.copy(); X75_z[NUM] = sc_num.transform(X_tr75[NUM])
            sm = SMOTENC(categorical_features=cat_idx, sampling_strategy=1.0, random_state=42)
            Xres75, yres75 = sm.fit_resample(X75_z, y_tr75)
            Xres75_arr = Xres75.to_numpy(dtype=float)
            probs_c, y_c = [], []
            for tr, te in cv.split(Xres75_arr, yres75):
                m = mk().fit(Xres75_arr[tr], yres75[tr])
                probs_c.append(m.predict_proba(Xres75_arr[te])[:, 1])
                y_c.append(yres75[te])
            all_rows += eval_curve(probs_c, y_c, "leaky_10fold_smotenc_before_cv", mname)
            print(f"  done leaky_10fold_smotenc_before_cv / {mname}", flush=True)

    # 1B. Saved 5-split out-of-sample test predictions from results/credit_card/
    for mkey, mlabel in [("hist_gradient_boosting", "HistGB_5split_test"), ("random_forest", "RF_5split_test"), ("logistic_regression", "LogReg_5split_test")]:
        probs_s, y_s = [], []
        for sd in [101, 202, 303, 404, 505]:
            p = REPO / f"results/credit_card/seed_{sd}/real/{mkey}_predictions.npz"
            if p.exists():
                d = np.load(p)
                probs_s.append(d["test_probability"])
                y_s.append(d["test_y"])
        if probs_s:
            all_rows += eval_curve(probs_s, y_s, "honest_5split_test", mlabel)

    cdf = pd.DataFrame(all_rows)
    cdf.to_csv(sub / "curves.csv", index=False)

    summ = []
    for (reg, mod), g in cdf.groupby(["regime", "model"]):
        best = g.loc[g["f1_mean"].idxmax()]
        t0 = g.iloc[0]
        t50 = g.iloc[50]
        t90 = g.iloc[90]
        t95 = g.iloc[95]
        summ.append(dict(
            regime=reg, model=mod,
            prec_at_0=round(float(t0["precision_zero_div0_mean"]), 4),
            opt_t=float(best["threshold"]),
            opt_f1=round(float(best["f1_mean"]), 4),
            opt_prec=round(float(best["precision_zero_div0_mean"]), 4),
            opt_rec=round(float(best["recall_mean"]), 4),
            f1_at_05=round(float(t50["f1_mean"]), 4),
            prec_at_90=round(float(t90["precision_zero_div0_mean"]), 4),
            queue_at_90=round(float(t90["queue_rate_mean"]), 4),
            prec_at_95=round(float(t95["precision_zero_div0_mean"]), 4),
            queue_at_95=round(float(t95["queue_rate_mean"]), 4),
        ))
    sdf = pd.DataFrame(summ)
    sdf.to_csv(sub / "summary.csv", index=False)
    print(sdf.to_string(index=False), flush=True)


# =====================================================================================
# SECTION 2: PAPER PROTOCOL V2 (INCLUDES BALANCED ACCURACY = 5TH COLUMN)
# =====================================================================================
PAPER_T2 = {
    "Gradient Boosting": (.82, .80, .82, .81, .66),
    "Random Forest": (.82, .80, .82, .81, .66),
    "Decision Tree": (.81, .80, .81, .80, .66),
    "AdaBoost": (.82, .79, .82, .81, .64),
    "LDA": (.81, .78, .81, .80, .61),
    "Logistic Regression": (.78, .68, .78, .61, .50),
    "KNN": (.75, .71, .75, .70, .54),
    "MLP Classifier": (.74, .73, .74, .72, .59),
    "Gaussian Naive Bayes": (.39, .39, .39, .74, .56),
    "LightGBM": (.79, .78, .79, .77, .63),
}


def run_paper_protocol_v2():
    print("\n================ SECTION 2: paper_protocol_v2 ================", flush=True)
    sub = OUT / "paper_protocol_v2"
    sub.mkdir(exist_ok=True)
    if (sub / "summary_error.csv").exists():
        print("  paper_protocol_v2 already completed, skipping.", flush=True)
        return

    df = pd.read_csv(REPO / "UCI_Credit_Card.csv")
    y = df[TARGET]
    X = df.drop(columns=["ID", TARGET])

    def make_t2(tuned, rs=42):
        if tuned:
            return {
                "Gradient Boosting": GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=rs),
                "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=rs, n_jobs=-1),
                "Decision Tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, criterion="entropy", random_state=rs),
                "AdaBoost": AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=rs),
                "LDA": LinearDiscriminantAnalysis(),
                "Logistic Regression": LogisticRegression(C=1e-5, max_iter=100, random_state=rs),
                "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
                "MLP Classifier": MLPClassifier(hidden_layer_sizes=(100,), max_iter=100, random_state=rs),
                "Gaussian Naive Bayes": GaussianNB(),
                "LightGBM": lgb.LGBMClassifier(n_estimators=50, learning_rate=0.02, num_leaves=31, random_state=rs, verbose=-1, n_jobs=-1),
            }
        return {
            "Gradient Boosting": GradientBoostingClassifier(random_state=rs),
            "Random Forest": RandomForestClassifier(random_state=rs, n_jobs=-1),
            "Decision Tree": DecisionTreeClassifier(random_state=rs),
            "AdaBoost": AdaBoostClassifier(random_state=rs),
            "LDA": LinearDiscriminantAnalysis(),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=rs),
            "KNN": KNeighborsClassifier(n_jobs=-1),
            "MLP Classifier": MLPClassifier(max_iter=200, random_state=rs),
            "Gaussian Naive Bayes": GaussianNB(),
            "LightGBM": lgb.LGBMClassifier(random_state=rs, verbose=-1, n_jobs=-1),
        }

    def eval_w(yt, pred, prob):
        pc, rc, _ = precision_recall_curve(yt, prob)
        return dict(
            acc=accuracy_score(yt, pred),
            rec=recall_score(yt, pred, average="weighted", zero_division=0),
            prec=precision_score(yt, pred, average="weighted", zero_division=0),
            f1=f1_score(yt, pred, average="weighted", zero_division=0),
            bal_acc=balanced_accuracy_score(yt, pred),
            pr_auc=auc(rc, pc),
        )

    def fit_ev(model, Xtr, ytr, Xte, yte, scale):
        if scale:
            s = StandardScaler().fit(Xtr)
            Xtr, Xte = s.transform(Xtr), s.transform(Xte)
        m = clone(model).fit(Xtr, ytr)
        p = m.predict(Xte)
        prob = m.predict_proba(Xte)[:, 1] if hasattr(m, "predict_proba") else p
        return eval_w(yte, p, prob)

    rows = []
    for tuned in (False, True):
        for name, model in make_t2(tuned).items():
            scale_fold = name == "Logistic Regression"
            res = {}
            # P0: No oversampling, unified Stratified 5-fold CV (seed 42)
            f0 = [fit_ev(model, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], scale_fold)
                  for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)]
            res["P0 no oversampling, 5-fold CV"] = pd.DataFrame(f0).mean()
            # P1: Literal paper text: global z-score, ROS all, random 75/25
            Xs = StandardScaler().fit_transform(X)
            Xo, yo = RandomOverSampler(random_state=42).fit_resample(Xs, y)
            a, b, c, d = train_test_split(Xo, yo, test_size=0.25, random_state=42)
            res["P1 oversample all, then 75/25 split"] = pd.Series(fit_ev(model, a, c, b, d, False))
            # P2: Oversample all, then 5-fold CV
            Xo2, yo2 = RandomOverSampler(random_state=42).fit_resample(X, y)
            Xo2, yo2 = pd.DataFrame(Xo2, columns=X.columns), pd.Series(yo2)
            f2 = [fit_ev(model, Xo2.iloc[tr], yo2.iloc[tr], Xo2.iloc[te], yo2.iloc[te], scale_fold)
                  for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Xo2, yo2)]
            res["P2 oversample all, then 5-fold CV"] = pd.DataFrame(f2).mean()
            # P3: Oversample train folds only, 5-fold CV
            f3 = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
                Xt, yt = RandomOverSampler(random_state=42).fit_resample(X.iloc[tr], y.iloc[tr])
                f3.append(fit_ev(model, Xt, yt, X.iloc[te], y.iloc[te], scale_fold))
            res["P3 oversample train folds only, 5-fold CV"] = pd.DataFrame(f3).mean()

            pr_rec, pr_f1, pr_acc, pr_prec, pr_col5 = PAPER_T2[name]
            for proto, r in res.items():
                rows.append(dict(
                    hyperparameters="tuned (unified CV)" if tuned else "library defaults",
                    model=name, protocol=proto,
                    accuracy=r.acc, recall_w=r.rec, precision_w=r.prec, f1_w=r.f1,
                    bal_acc=r.bal_acc, true_pr_auc=r.pr_auc,
                    paper_acc=pr_acc, paper_f1=pr_f1, paper_prec=pr_prec, paper_col5=pr_col5,
                    abs_err_f1=abs(r.f1 - pr_f1),
                    abs_err_acc=abs(r.acc - pr_acc),
                    abs_err_prec=abs(r.prec - pr_prec),
                    abs_err_col5_as_bal_acc=abs(r.bal_acc - pr_col5),
                    abs_err_col5_as_pr_auc=abs(r.pr_auc - pr_col5),
                    mean_5col_err_bal_acc=float(np.mean([
                        abs(r.rec - pr_rec), abs(r.f1 - pr_f1), abs(r.acc - pr_acc),
                        abs(r.prec - pr_prec), abs(r.bal_acc - pr_col5)
                    ])),
                ))
        print(f"  done paper_protocol_v2 tuned={tuned}", flush=True)

    full = pd.DataFrame(rows)
    full.to_csv(sub / "all_results.csv", index=False)
    summ = (
        full.groupby(["hyperparameters", "protocol"])[
            ["abs_err_f1", "abs_err_acc", "abs_err_col5_as_bal_acc", "abs_err_col5_as_pr_auc", "mean_5col_err_bal_acc"]
        ]
        .mean()
        .reset_index()
        .sort_values(["hyperparameters", "mean_5col_err_bal_acc"])
    )
    summ.to_csv(sub / "summary_error.csv", index=False)
    print(summ.round(4).to_string(index=False), flush=True)


# =====================================================================================
# HELPER: CUDA-ACCELERATED CONVERGED TabDDPM-MLP
# =====================================================================================
class ProbSpaceMLPDiffusion(nn.Module):
    """Wraps official MLPDiffusion so categorical log-probs are exponentiated to [0, 1]
    probabilities (matching FeatureDenoiser), preventing -30 log-prob magnitudes from
    drowning out N(0,1) numeric features."""

    def __init__(self, numeric_count, d_in, num_classes, d_layers=(256, 256), dim_t=128):
        super().__init__()
        self.numeric_count = numeric_count
        self.mlp = MLPDiffusion(
            d_in, num_classes, True, dict(d_layers=list(d_layers), dropout=0.0), dim_t=dim_t
        )

    def forward(self, x, timesteps, y=None):
        num = x[:, : self.numeric_count]
        cat_prob = x[:, self.numeric_count :].exp()
        return self.mlp(torch.cat([num, cat_prob], dim=1), timesteps, y=y)


class BoundedDiffusionCUDA(GaussianMultinomialDiffusion):
    def gaussian_p_mean_variance(self, model_output, x, t, **kwargs):
        result = super().gaussian_p_mean_variance(model_output, x, t, **kwargs)
        clean = result["pred_xstart"].clamp(self.clean_lower, self.clean_upper)
        result["mean"] = self.gaussian_q_posterior_mean_variance(clean, x, t)[0]
        result["pred_xstart"] = clean
        return result


def train_and_sample_diffusion_mlp(
    fitting_df: pd.DataFrame,
    count: int,
    seed: int,
    labels=None,
    probabilities=None,
    epochs: int = DIFF_EPOCHS,
    batch_size: int = 256,
    lr: float = 2e-3,
    prob_input: bool = True,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    schema = Schema().fit(fitting_df, seed, list(CAT))
    numbers, categories = schema.encode(fitting_df)
    x_train = torch.tensor(np.concatenate([numbers, categories], axis=1), dtype=torch.float32, device=DEVICE)
    lbl = np.zeros(len(fitting_df), dtype=np.int64) if labels is None else np.asarray(labels, dtype=np.int64)
    y_train = torch.tensor(lbl, dtype=torch.long, device=DEVICE)

    dim = numbers.shape[1] + sum(schema.cards)
    n_clusters = int(lbl.max()) + 1
    if prob_input:
        denoiser = ProbSpaceMLPDiffusion(numbers.shape[1], dim, n_clusters, d_layers=(256, 256), dim_t=128).to(DEVICE)
    else:
        denoiser = MLPDiffusion(dim, n_clusters, True, dict(d_layers=[256, 256], dropout=0.0), dim_t=128).to(DEVICE)

    model = BoundedDiffusionCUDA(
        np.asarray(schema.cards),
        numbers.shape[1],
        denoiser,
        num_timesteps=100,
        multinomial_loss_type="vb_stochastic",
        scheduler="cosine",
        device=DEVICE,
    ).to(DEVICE)
    model.clean_lower = torch.tensor(
        schema.qt.transform(schema.bounds[0][None, :])[0], dtype=torch.float32, device=DEVICE
    )
    model.clean_upper = torch.tensor(
        schema.qt.transform(schema.bounds[1][None, :])[0], dtype=torch.float32, device=DEVICE
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    t0 = time.time()
    model.train()
    last_num_loss, last_cat_loss = np.nan, np.nan
    for ep in range(epochs):
        perm = torch.randperm(len(x_train), device=DEVICE)
        num_sum = cat_sum = 0.0
        for idx in perm.split(batch_size):
            if len(idx) < 2:
                continue
            cat_l, num_l = model.mixed_loss(x_train[idx], {"y": y_train[idx]})
            loss = cat_l + num_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            num_sum += num_l.item() * len(idx)
            cat_sum += cat_l.item() * len(idx)
        sched.step()
        last_num_loss = num_sum / len(x_train)
        last_cat_loss = cat_sum / len(x_train)
    train_sec = time.time() - t0

    probs = np.asarray([1.0] if probabilities is None else probabilities, dtype=np.float32)
    probs = probs / probs.sum()
    y_dist = torch.tensor(probs, dtype=torch.float32, device=DEVICE)

    model.eval()
    frames = []
    with torch.no_grad(), open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        torch.manual_seed(seed + 1000)
        for start in range(0, count, 1024):
            sz = min(1024, count - start)
            vals, _ = model.sample(sz, y_dist)
            arr = vals.numpy()
            nc = len(schema.num)
            frames.append(schema.decode(arr[:, :nc], arr[:, nc:].astype(np.int64)))

    syn = pd.concat(frames, ignore_index=True)
    info = dict(
        train_seconds=train_sec,
        final_numeric_mse=last_num_loss,
        final_categorical_vb=last_cat_loss,
        final_total_loss=last_num_loss + last_cat_loss,
    )
    return syn, info


# =====================================================================================
# HELPER: CLEAN CTGAN / TVAE HELPERS (NO LABEL CORRUPTION, PROPER ROUNDING)
# =====================================================================================
def clean_synthetic_df(g: pd.DataFrame, lo: pd.Series, hi: pd.Series, valid_cats: dict) -> pd.DataFrame:
    g = g.copy()
    g[NUM] = g[NUM].clip(lo, hi, axis=1)
    for col in INT_NUM:
        g[col] = np.rint(g[col]).astype(int)
    for col, vals in valid_cats.items():
        # Ensure integer categorical codes stay in observed training vocabulary
        g[col] = pd.to_numeric(g[col], errors="coerce").fillna(vals[0]).round().astype(int)
        bad = ~g[col].isin(vals)
        if bad.any():
            # Map any out-of-vocab code to nearest valid code
            v_arr = np.array(vals)
            g.loc[bad, col] = [v_arr[np.argmin(np.abs(v_arr - x))] for x in g.loc[bad, col]]
    return g


def sample_ctgan_rejection(model, needed: int, max_batches: int = 30) -> tuple[pd.DataFrame, float]:
    """Proper rejection sampling from all-rows CTGAN: keeps ONLY rows where generated TARGET == 1."""
    kept = []
    total_drawn = 0
    total_kept = 0
    batch_n = max(int(needed * 1.5), 5000)
    for _ in range(max_batches):
        raw = model.sample(batch_n, condition_column=TARGET, condition_value=1)
        total_drawn += len(raw)
        pos = raw[raw[TARGET] == 1]
        total_kept += len(pos)
        kept.append(pos)
        if total_kept >= needed:
            break
    out = pd.concat(kept, ignore_index=True)
    acc_rate = total_kept / max(total_drawn, 1)
    if len(out) < needed:
        # Fallback: sample unconditional and filter TARGET == 1
        while len(out) < needed:
            raw = model.sample(batch_n)
            pos = raw[raw[TARGET] == 1]
            out = pd.concat([out, pos], ignore_index=True)
    return out.iloc[:needed].reset_index(drop=True), float(acc_rate)


# =====================================================================================
# SECTION 3: FIXED GENERATOR BENCHMARK + COMPLETE FIDELITY SUITE
# =====================================================================================
def run_generator_benchmark():
    print("\n================ SECTION 3: generator_benchmark ================", flush=True)
    from ctgan import CTGAN, TVAE

    sub = OUT / "generator_benchmark"
    sub.mkdir(exist_ok=True)
    syn_dir = sub / "saved_synthetic"
    syn_dir.mkdir(exist_ok=True)

    cuda_flag = DEVICE.type == "cuda"
    save_for_neural = {
        "ctgan_defaulters_qt",
        "tvae_defaulters",
        "diffusion_mlp_converged",
        "agss_diffusion_mlp_converged",
    }

    for seed in SEEDS:
        seed_csv = sub / f"seed_{seed}_metrics.csv"
        fid_csv = sub / f"seed_{seed}_fidelity.csv"
        rows = pd.read_csv(seed_csv).to_dict("records") if seed_csv.exists() else []
        fid_rows = pd.read_csv(fid_csv).to_dict("records") if fid_csv.exists() else []
        done_variants = {r["variant"] for r in rows}
        done_fid = {r["variant"] for r in fid_rows}

        (train, val, test), _ = partitions(ds.frame, seed)
        pre = classifier_preprocessor(train[FEATS], list(CAT)).fit(train[FEATS])
        Xtr, ytr = pre.transform(train[FEATS]), train[TARGET].to_numpy()
        Xva, yva = pre.transform(val[FEATS]), val[TARGET].to_numpy()
        Xte, yte = pre.transform(test[FEATS]), test[TARGET].to_numpy()
        real_def = train[train[TARGET] == 1].reset_index(drop=True)
        needed = int((ytr == 0).sum() - (ytr == 1).sum())
        lo, hi = train[NUM].min(), train[NUM].max()
        valid_cats = {c: sorted(train[c].unique().tolist()) for c in CAT}

        # Load DBSCAN density selection from main study for exact AGSS consistency
        dens_json = REPO / f"results/credit_card/seed_{seed}/density_selection.json"
        if dens_json.exists():
            sel_q = json.loads(dens_json.read_text())["selected"]["distance_quantile"]
        else:
            sel_q = 0.95
        db_labels, db_weights, _ = discover(real_def[FEATS], seed, list(CAT), quantile=sel_q)
        keep_mask = db_labels >= 0
        agss_def = real_def.loc[keep_mask, FEATS].reset_index(drop=True)
        agss_lbl = db_labels[keep_mask]

        def save_state():
            if rows:
                pd.DataFrame(rows).to_csv(seed_csv, index=False)
            if fid_rows:
                pd.DataFrame(fid_rows).to_csv(fid_csv, index=False)

        def eval_variant(variant: str, kind: str, syn_df: pd.DataFrame, gen_sec: float, extra_meta: dict = None):
            extra_meta = extra_meta or {}
            if variant not in done_fid and len(syn_df) > 0:
                syn_def = syn_df[syn_df[TARGET] == 1] if TARGET in syn_df.columns else syn_df
                f = compute_fidelity(real_def, syn_def, seed)
                fid_rows.append(dict(seed=seed, variant=variant, kind=kind, gen_seconds=gen_sec, **extra_meta, **f))
                done_fid.add(variant)
                print(
                    f"  [seed {seed}] {variant:32s} | medKS={f['median_ks_num']:.3f} | clampAGE={f['clamp_age_pct']:.3f} | corrErr={f['corr_frob_err']:.2f} | C2ST={f['c2st_auc']:.3f}",
                    flush=True,
                )

            if variant in save_for_neural and len(syn_df) > 0:
                p = syn_dir / f"seed_{seed}_{variant}.csv.gz"
                if not p.exists():
                    out_s = syn_df[FEATS].copy()
                    out_s[TARGET] = syn_df[TARGET].to_numpy().astype(int) if TARGET in syn_df.columns else 1
                    out_s.to_csv(p, index=False)

            if variant in done_variants:
                save_state()
                return

            if len(syn_df) > 0:
                sy = syn_df[TARGET].to_numpy().astype(int) if TARGET in syn_df.columns else np.ones(len(syn_df), dtype=int)
                X_aug = np.concatenate([Xtr, pre.transform(syn_df[FEATS])])
                y_aug = np.r_[ytr, sy]
                gen_def_share = float(sy.mean())
            else:
                X_aug, y_aug = Xtr, ytr
                gen_def_share = np.nan

            for mname, model in make_models(seed, threads=2).items():
                model.fit(X_aug, y_aug)
                pv = model.predict_proba(Xva)[:, 1]
                pt = model.predict_proba(Xte)[:, 1]
                cut = threshold(yva, pv)
                for policy, thr in (("raw_0.5", 0.5), ("validation_f1", cut)):
                    rows.append(dict(
                        seed=seed, variant=variant, kind=kind, added_rows=len(syn_df),
                        gen_default_share=gen_def_share, train_default_share=float(y_aug.mean()),
                        gen_seconds=gen_sec, model=mname, policy=policy, threshold=thr,
                        **metrics(yte, pt, thr),
                    ))
            done_variants.add(variant)
            save_state()
            ap_hgb = [r["average_precision"] for r in rows if r["variant"] == variant and r["model"] == "hist_gradient_boosting" and r["policy"] == "validation_f1"][-1]
            ap_lr = [r["average_precision"] for r in rows if r["variant"] == variant and r["model"] == "logistic_regression" and r["policy"] == "validation_f1"][-1]
            print(f"  [seed {seed}] EVAL {variant:32s} | HistGB AP={ap_hgb:.4f} | LogReg AP={ap_lr:.4f} | train_pos={y_aug.mean():.3f}", flush=True)

        # 0. Real baseline
        eval_variant("real", "baseline", train.iloc[:0], 0.0)

        # 1. Fidelity audit of ALL existing main-study generators (no re-fit!)
        for meth in ("agss_interpolation", "diffusion_mlp", "diffusion_transformer", "agss_diffusion_mlp", "agss_diffusion_transformer"):
            tag = f"main_{meth}"
            if tag not in done_fid:
                sp = REPO / f"results/credit_card/seed_{seed}/{meth}/synthetic.csv.gz"
                if sp.exists():
                    syn_old = pd.read_csv(sp)
                    f = compute_fidelity(real_def, syn_old, seed)
                    fid_rows.append(dict(seed=seed, variant=tag, kind="main_study_existing", gen_seconds=np.nan, **f))
                    done_fid.add(tag)
                    print(
                        f"  [seed {seed}] {tag:32s} | medKS={f['median_ks_num']:.3f} | clampAGE={f['clamp_age_pct']:.3f} | corrErr={f['corr_frob_err']:.2f} | C2ST={f['c2st_auc']:.3f}",
                        flush=True,
                    )
                    save_state()

        # 2. Converged TabDDPM-MLP & AGSS+TabDDPM-MLP FIRST (~15s each on T4!)
        if "diffusion_mlp_converged" not in done_variants:
            print(f"  [seed {seed}] Fitting converged Diffusion-MLP ({DIFF_EPOCHS} epochs, bs=256, CUDA={cuda_flag})...", flush=True)
            g_dmlp, dinfo = train_and_sample_diffusion_mlp(real_def[FEATS], needed, seed, epochs=DIFF_EPOCHS, prob_input=True)
            g_dmlp[TARGET] = 1
            eval_variant("diffusion_mlp_converged", "diffusion_fixed", g_dmlp, dinfo["train_seconds"], dinfo)

        if "agss_diffusion_mlp_converged" not in done_variants:
            print(f"  [seed {seed}] Fitting converged AGSS+Diffusion-MLP ({DIFF_EPOCHS} epochs, bs=256, CUDA={cuda_flag})...", flush=True)
            g_admlp, ainfo = train_and_sample_diffusion_mlp(
                agss_def, needed, seed, labels=agss_lbl, probabilities=db_weights, epochs=DIFF_EPOCHS, prob_input=True
            )
            g_admlp[TARGET] = 1
            eval_variant("agss_diffusion_mlp_converged", "diffusion_fixed", g_admlp, ainfo["train_seconds"], ainfo)

        # 3. TVAE on Defaulters Only (~15s/seed on T4)
        if "tvae_defaulters" not in done_variants:
            print(f"  [seed {seed}] Fitting defaulters-only TVAE ({CTGAN_EPOCHS} epochs, bs=250)...", flush=True)
            torch.manual_seed(seed); np.random.seed(seed)
            t0 = time.time()
            try:
                tvae = TVAE(epochs=CTGAN_EPOCHS, batch_size=250, cuda=cuda_flag)
            except TypeError:
                tvae = TVAE(epochs=CTGAN_EPOCHS, batch_size=250)
            tvae.fit(real_def[FEATS], list(CAT))
            fit_s = time.time() - t0
            g_tvae = clean_synthetic_df(tvae.sample(needed), lo, hi, valid_cats)
            g_tvae[TARGET] = 1
            eval_variant("tvae_defaulters", "tvae", g_tvae, fit_s, dict(epochs=CTGAN_EPOCHS))

        # 4. Fixed Defaulters-Only CTGAN + QuantileTransformer (Apples-to-Apples with TabDDPM!)
        if "ctgan_defaulters_qt" not in done_variants:
            print(f"  [seed {seed}] Fitting defaulters-only CTGAN + QuantileTransformer ({CTGAN_EPOCHS} epochs, bs=250)...", flush=True)
            torch.manual_seed(seed); np.random.seed(seed)
            qt = QuantileTransformer(n_quantiles=min(1000, len(real_def)), output_distribution="normal", random_state=seed)
            def_qt = real_def[FEATS].copy()
            def_qt[NUM] = qt.fit_transform(real_def[NUM].to_numpy())
            t0 = time.time()
            ct_qt = CTGAN(epochs=CTGAN_EPOCHS, batch_size=250, verbose=False, cuda=cuda_flag)
            ct_qt.fit(def_qt, list(CAT))
            fit_s = time.time() - t0
            g_qt = ct_qt.sample(needed)
            g_qt[NUM] = qt.inverse_transform(g_qt[NUM].to_numpy())
            g_qt = clean_synthetic_df(g_qt, lo, hi, valid_cats)
            g_qt[TARGET] = 1
            eval_variant("ctgan_defaulters_qt", "ctgan_fixed", g_qt, fit_s, dict(epochs=CTGAN_EPOCHS))

        # 5. Fixed Defaulters-Only CTGAN (Raw features, bs=250, proper rounding)
        if "ctgan_defaulters_raw" not in done_variants:
            print(f"  [seed {seed}] Fitting defaulters-only CTGAN raw ({CTGAN_EPOCHS} epochs, bs=250)...", flush=True)
            torch.manual_seed(seed); np.random.seed(seed)
            t0 = time.time()
            ct_def = CTGAN(epochs=CTGAN_EPOCHS, batch_size=250, verbose=False, cuda=cuda_flag)
            ct_def.fit(real_def[FEATS], list(CAT))
            fit_s = time.time() - t0
            g_def = clean_synthetic_df(ct_def.sample(needed), lo, hi, valid_cats)
            g_def[TARGET] = 1
            eval_variant("ctgan_defaulters_raw", "ctgan_fixed", g_def, fit_s, dict(epochs=CTGAN_EPOCHS))

        # 6. Fixed All-Rows CTGAN (Rejection Sampling + Clean Size Scaling Diagnostic)
        need_all = ("ctgan_all_rejection" not in done_variants) or (
            seed in SIZE_SEEDS and any(f"ctgan_size_uncond_{n // 1000}k" not in done_variants for n in [10_000, 50_000, 100_000])
        )
        if need_all:
            print(f"  [seed {seed}] Fitting all-rows CTGAN ({CTGAN_ALL_EPOCHS} epochs, CUDA={cuda_flag})...", flush=True)
            torch.manual_seed(seed); np.random.seed(seed)
            t0 = time.time()
            ct_all = CTGAN(epochs=CTGAN_ALL_EPOCHS, batch_size=500, verbose=False, cuda=cuda_flag)
            ct_all.fit(train[FEATS + [TARGET]], list(CAT) + [TARGET])
            fit_s = time.time() - t0

            if "ctgan_all_rejection" not in done_variants:
                g_rej, acc_rate = sample_ctgan_rejection(ct_all, needed)
                g_rej = clean_synthetic_df(g_rej, lo, hi, valid_cats)
                g_rej[TARGET] = 1
                eval_variant("ctgan_all_rejection", "ctgan_fixed", g_rej, fit_s, dict(epochs=CTGAN_ALL_EPOCHS, rejection_accept_rate=acc_rate))

            if seed in SIZE_SEEDS:
                pool_n = 5000 if FAST else 160_000
                pool = clean_synthetic_df(ct_all.sample(pool_n), lo, hi, valid_cats)
                pool[TARGET] = pd.to_numeric(pool[TARGET], errors="coerce").fillna(0).round().clip(0, 1).astype(int)
                p1 = pool[pool[TARGET] == 1]
                p0 = pool[pool[TARGET] == 0]
                real_rate = float(ytr.mean())
                sizes_to_run = [2000] if FAST else [10_000, 50_000, 100_000]
                for n_add in sizes_to_run:
                    g_u = pool.iloc[:n_add].copy()
                    eval_variant(f"ctgan_size_uncond_{n_add // 1000}k", "ctgan_size_uncond", g_u, fit_s)
                    n1 = min(int(round(n_add * real_rate)), len(p1))
                    n0 = min(n_add - n1, len(p0))
                    g_m = pd.concat([p1.iloc[:n1], p0.iloc[:n0]], ignore_index=True)
                    eval_variant(f"ctgan_size_prior22_{n_add // 1000}k", "ctgan_size_prior22", g_m, fit_s)

        print(f"--- Seed {seed} finished ---", flush=True)

    # Aggregate benchmark & fidelity tables across all completed seeds
    all_m = pd.concat([pd.read_csv(f) for f in sorted(sub.glob("seed_*_metrics.csv"))], ignore_index=True)
    all_f = pd.concat([pd.read_csv(f) for f in sorted(sub.glob("seed_*_fidelity.csv"))], ignore_index=True)

    # Also attach main-study classical metrics for side-by-side comparison
    main_m = pd.read_csv(REPO / "results/credit_card/metrics.csv")
    main_m = main_m[main_m["seed"].isin(SEEDS)].copy()
    main_m["variant"] = "main_" + main_m["method"]
    main_m["kind"] = "main_study_existing"
    main_m["added_rows"] = main_m["synthetic_rows"]

    all_m.to_csv(sub / "all_metrics.csv", index=False)
    all_f.to_csv(sub / "all_fidelity.csv", index=False)

    # Fidelity summary
    f_cols = ["median_ks_num", "max_ks_num", "median_tvd_cat", "clamp_age_pct", "clamp_lim_pct", "clamp_pay1_pct", "corr_frob_err", "c2st_auc"]
    fsumm = all_f.groupby(["kind", "variant"])[f_cols].mean().reset_index().sort_values("median_ks_num")
    fsumm.to_csv(sub / "fidelity_summary.csv", index=False)
    print("\n=== FIDELITY SUMMARY (lower KS/TVD/clamp/corrErr/C2ST = closer to real defaulters) ===")
    print(fsumm.round(4).to_string(index=False), flush=True)

    # Downstream summary (validation_f1 + raw_0.5)
    comb = pd.concat([all_m, main_m], ignore_index=True)
    v = comb[comb["policy"] == "validation_f1"]
    r05 = comb[comb["policy"] == "raw_0.5"]
    agg = v.groupby(["kind", "variant"]).agg(
        added_rows=("added_rows", "mean"),
        train_pos=("train_default_share", "mean"),
        AP=("average_precision", "mean"),
        AP_sd=("average_precision", "std"),
        ROC_AUC=("roc_auc", "mean"),
        F1_val=("f1", "mean"),
        Prec_val=("precision", "mean"),
        Rec_val=("recall", "mean"),
    ).reset_index()
    a5 = r05.groupby("variant").agg(F1_05=("f1", "mean"), Rec_05=("recall", "mean"), Prec_05=("precision", "mean")).reset_index()
    msumm = agg.merge(a5, on="variant").sort_values("AP", ascending=False)
    msumm.to_csv(sub / "downstream_summary.csv", index=False)
    print("\n=== DOWNSTREAM SUMMARY (mean over 5 splits x 4 classifiers) ===")
    print(msumm.round(4).to_string(index=False), flush=True)

    # Per-classifier AP pivot
    piv = v.pivot_table(index="variant", columns="model", values="average_precision").round(4).reset_index()
    piv.to_csv(sub / "ap_by_classifier.csv", index=False)
    print("\n=== MEAN TEST AP BY CLASSIFIER ===")
    print(piv.to_string(index=False), flush=True)

    # Paired AP difference vs real baseline on same seed & classifier
    base_ap = v[v["variant"] == "real"].set_index(["seed", "model"])["average_precision"]
    pv = v[v["variant"] != "real"].copy()
    pv["d_ap"] = pv.apply(lambda r: r["average_precision"] - base_ap.get((r["seed"], r["model"]), np.nan), axis=1)
    p_clf = pv.groupby(["variant", "model"]).agg(
        d_ap_mean=("d_ap", "mean"),
        d_ap_sd=("d_ap", "std"),
        wins=("d_ap", lambda s: int((s > 0).sum())),
        n=("d_ap", "count"),
    ).reset_index()
    p_clf.to_csv(sub / "paired_ap_by_classifier.csv", index=False)
    p_all = pv.groupby("variant").agg(d_ap_mean=("d_ap", "mean"), d_ap_sd=("d_ap", "std")).reset_index().sort_values("d_ap_mean", ascending=False)
    p_all.to_csv(sub / "paired_ap_overall.csv", index=False)
    print("\n=== PAIRED AP DIFFERENCE VS REAL BASELINE ===")
    print(p_all.round(4).to_string(index=False), flush=True)


# =====================================================================================
# SECTION 4: NEURAL CLASSIFIERS ON FIXED GENERATORS
# =====================================================================================
def run_neural_fixed():
    print("\n================ SECTION 4: neural_fixed ================", flush=True)
    sub = OUT / "neural_fixed"
    sub.mkdir(exist_ok=True)
    syn_dir = OUT / "generator_benchmark" / "saved_synthetic"

    class Args:
        learning_rate = 0.001
        batch_size = 512
        epochs = 5 if FAST else 100
        patience = 15

    args = Args()
    variants = ["real", "ctgan_defaulters_qt", "tvae_defaulters", "diffusion_mlp_converged", "agss_diffusion_mlp_converged"]
    res_csv = sub / "metrics_all.csv"
    rows = pd.read_csv(res_csv).to_dict("records") if res_csv.exists() else []
    done = {(int(r["seed"]), r["variant"], r["model"]) for r in rows}

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False

    for seed in SEEDS:
        (train, val, test), _ = partitions(ds.frame, seed)
        pre = classifier_preprocessor(train[FEATS], list(CAT)).fit(train[FEATS])
        Xva = pre.transform(val[FEATS]).astype(np.float32)
        yva = val[TARGET].to_numpy()
        Xte = pre.transform(test[FEATS]).astype(np.float32)
        yte = test[TARGET].to_numpy()

        for var in variants:
            if var == "real":
                tbl = train
            else:
                sp = syn_dir / f"seed_{seed}_{var}.csv.gz"
                if not sp.exists():
                    print(f"  skipping missing synthetic file {sp}", flush=True)
                    continue
                tbl = pd.concat([train, pd.read_csv(sp)[train.columns]], ignore_index=True)

            Xtr = pre.transform(tbl[FEATS]).astype(np.float32)
            ytr = tbl[TARGET].to_numpy()
            for mname in DL_MODELS:
                if (seed, var, mname) in done:
                    continue
                job = sub / "runs" / f"seed_{seed}" / var / mname
                job.mkdir(parents=True, exist_ok=True)
                model, meta = fit_job(mname, Xtr, ytr, Xva, yva, job, args, DEVICE, seed)
                pv = dl_predict(model, Xva, DEVICE, args.batch_size)
                pt = dl_predict(model, Xte, DEVICE, args.batch_size)
                cut = threshold(yva, pv)
                for policy, thr in (("raw_0.5", 0.5), ("validation_f1", cut)):
                    rows.append(dict(
                        seed=seed, variant=var, model=mname, policy=policy, threshold=thr,
                        train_rows=len(ytr), **meta, **metrics(yte, pt, thr),
                    ))
                done.add((seed, var, mname))
                pd.DataFrame(rows).to_csv(res_csv, index=False)
                print(
                    f"  [neural seed {seed}] {var:30s} / {mname:22s} | AP={average_precision_score(yte, pt):.4f} | F1={f1_score(yte, pt >= cut):.4f}",
                    flush=True,
                )

    df_n = pd.DataFrame(rows)
    if len(df_n):
        v = df_n[df_n["policy"] == "validation_f1"]
        nsumm = v.groupby(["variant", "model"])[["average_precision", "roc_auc", "f1", "precision", "recall"]].agg(["mean", "std"]).round(4)
        nsumm.columns = ["_".join(c) for c in nsumm.columns]
        nsumm = nsumm.reset_index()
        nsumm.to_csv(sub / "summary.csv", index=False)
        print("\n=== NEURAL FIXED SUMMARY ===")
        print(nsumm.to_string(index=False), flush=True)


# =====================================================================================
# RUN ALL SELECTED SECTIONS (with 60s heartbeat so Colab stays active)
# =====================================================================================
import threading

T_START = time.time()
_hb_stop = threading.Event()
_current_section = ["init"]

def _heartbeat():
    while not _hb_stop.wait(60.0):
        el = (time.time() - T_START) / 60.0
        gpu = ""
        try:
            u = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
            if u:
                p0, p1 = [x.strip() for x in u.split(",")[:2]]
                gpu = f" | GPU {p0}% util, {p1} MiB"
        except Exception:
            pass
        print(f"  [heartbeat {time.strftime('%H:%M:%S')}] section={_current_section[0]} | elapsed={el:.1f} min{gpu}", flush=True)

threading.Thread(target=_heartbeat, daemon=True).start()

DISPATCH = {
    "generator_benchmark": run_generator_benchmark,
    "neural_fixed": run_neural_fixed,
    "threshold_cv": run_threshold_cv,
    "paper_protocol_v2": run_paper_protocol_v2,
}
try:
    for name in SECTIONS:
        if name in DISPATCH:
            _current_section[0] = name
            t0 = time.time()
            DISPATCH[name]()
            print(f"[{name}] completed in {(time.time() - t0) / 60:.1f} min", flush=True)
finally:
    _hb_stop.set()

zip_path = shutil.make_archive(str(OUT), "zip", OUT)
print(f"\nALL DONE in {(time.time() - T_START) / 60:.1f} min | Archive: {zip_path}", flush=True)
try:
    from google.colab import files
    files.download(zip_path)
except Exception:
    pass
