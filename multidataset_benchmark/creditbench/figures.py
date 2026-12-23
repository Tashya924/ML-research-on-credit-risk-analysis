"""Generates 9 crisp 260-DPI publication-ready matplotlib figures per dataset from stage CSVs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATASET_SPECS

# Palette matching our verified UCI publication report
NAVY = "#1B365D"
STEEL = "#2B5C8F"
TEAL = "#1F8A70"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def _style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "grid.color": "#94A3B8",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _short_variant(v: str) -> str:
    mapping = {
        "real": "Real (Baseline)",
        "diffusion_mlp_converged": "TabDDPM-MLP (Conv.)",
        "agss_diffusion_mlp_converged": "AGSS + TabDDPM-MLP",
        "diffusion_transformer": "TabDDPM-Transformer",
        "agss_diffusion_transformer": "AGSS + TabDDPM-Trf",
        "agss_interpolation": "AGSS Interpolation",
        "ctgan_defaulters_raw": "CTGAN (Min. Raw)",
        "ctgan_defaulters_qt": "CTGAN (Min. QT)",
        "ctgan_all_rejection": "CTGAN (All Rejection)",
        "tvae_defaulters": "TVAE (Minority)",
    }
    return mapping.get(v, v.replace("_", " "))


def _short_model(m: str) -> str:
    return {
        "logistic_regression": "LogReg",
        "hist_gradient_boosting": "HistGB",
        "random_forest": "RandomForest",
        "extra_trees": "ExtraTrees",
        "mlp_classifier": "Neural MLP",
        "transformer_classifier": "Neural Trf",
    }.get(m, m)


# -------------------------------------------------------------------------------------
# FIG 1: EDA OVERVIEW
# -------------------------------------------------------------------------------------
def plot_eda_overview(ds_results: Path, out: Path, title: str):
    prof_p = ds_results / "eda/profile.json"
    miss_p = ds_results / "eda/missingness.csv"
    corr_p = ds_results / "eda/target_correlations.csv"
    if not prof_p.exists():
        return
    prof = json.loads(prof_p.read_text())
    miss = pd.read_csv(miss_p)
    corr = pd.read_csv(corr_p)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # Panel A: Class balance
    ax = axes[0]
    counts = [prof["n_negative"], prof["n_positive"]]
    labels = ["Negative (0)", "Positive (1)"]
    bars = ax.bar(labels, counts, color=[STEEL, CRIMSON], width=0.52)
    ax.set_title("A. Target Class Distribution")
    ax.set_ylabel("Row Count")
    for b, c in zip(bars, counts):
        pct = 100.0 * c / max(1, prof["rows_used"])
        ax.text(b.get_x() + b.get_width() / 2, c, f"{c:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, max(counts) * 1.22)

    # Panel B: Top missing columns (or feature type split if 0 missing)
    ax = axes[1]
    top_miss = miss[miss["missing_pct"] > 0].head(10)
    if len(top_miss) > 0:
        ax.barh(top_miss["feature"][::-1], top_miss["missing_pct"][::-1], color=AMBER, height=0.65)
        ax.set_title("B. Top Missing-Value Features (%)")
        ax.set_xlabel("Missing (%)")
        ax.tick_params(axis="y", labelsize=7)
    else:
        kinds = ["Numeric", "Categorical"]
        vals = [prof["n_numeric"], prof["n_categorical"]]
        bars = ax.bar(kinds, vals, color=[TEAL, NAVY], width=0.5)
        ax.set_title("B. Feature Composition (0% Missing)")
        ax.set_ylabel("Feature Count")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(vals) * 1.25 + 1)

    # Panel C: Top 10 target correlations
    ax = axes[2]
    top_c = corr.head(10).iloc[::-1]
    cols = [CRIMSON if v > 0 else STEEL for v in top_c["corr_with_target"]]
    ax.barh(top_c["feature"], top_c["corr_with_target"], color=cols, height=0.65)
    ax.axvline(0, color="#334155", linewidth=0.8)
    ax.set_title("C. Top-10 Numeric Target Correlations")
    ax.set_xlabel("Pearson r with Target")
    ax.tick_params(axis="y", labelsize=7)

    fig.suptitle(f"{title} - Exploratory Data Profile", fontsize=10.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out)


# -------------------------------------------------------------------------------------
# FIG 2: CORRELATION HEATMAP
# -------------------------------------------------------------------------------------
def plot_corr_heatmap(ds_results: Path, out: Path, title: str):
    p = ds_results / "eda/top20_corr_matrix.csv"
    if not p.exists():
        return
    mat = pd.read_csv(p).set_index("feature")
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    im = ax.imshow(mat.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ticks = np.arange(len(mat.columns))
    short_names = [c[:18] + ".." if len(c) > 20 else c for c in mat.columns]
    ax.set_xticks(ticks)
    ax.set_xticklabels(short_names, rotation=55, ha="right", fontsize=6.8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(short_names, fontsize=6.8)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Pearson r", fontsize=8)
    ax.set_title(f"{title} - Top-20 Predictor + Target Correlation Matrix", pad=10)
    fig.tight_layout()
    _save(fig, out)


# -------------------------------------------------------------------------------------
# FIG 3: LEAKAGE AUDIT (BROAD 10-MODEL + CONTROLLED MULTI-SPLIT)
# -------------------------------------------------------------------------------------
def plot_leakage_audit(ds_results: Path, out: Path, title: str):
    bp = ds_results / "leak_audit/broad_10model_leak.csv"
    cp = ds_results / "leak_audit/controlled_5split_summary.csv"
    if not bp.exists() or not cp.exists():
        return
    bdf = pd.read_csv(bp).sort_values("f1_inflation_vs_honest_ros", ascending=True)
    cdf = pd.read_csv(cp)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel A: Broad 10-model F1 gap
    ax = axes[0]
    y = np.arange(len(bdf))
    h = 0.36
    ax.barh(y + h / 2, bdf["leaky_f1_05"], height=h, color=CRIMSON, alpha=0.88, label="Leaky ROS-Before-Split (F1 @ 0.5)")
    ax.barh(y - h / 2, bdf["honest_ros_f1_05"], height=h, color=STEEL, alpha=0.92, label="Honest Train-Only ROS (F1 @ 0.5)")
    ax.set_yticks(y)
    ax.set_yticklabels(bdf["model"], fontsize=7.5)
    ax.set_xlabel("Positive-Class F1 Score")
    ax.set_title("A. Round-1 10-Classifier Leakage Inflation")
    ax.set_xlim(0, 1.08)
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel B: Controlled duplicate-safe multi-split AP & F1 (val-tuned)
    ax = axes[1]
    models = sorted(cdf["model"].unique())
    x = np.arange(len(models))
    w = 0.25
    regimes = [
        ("leaky_ros_before_split", "Leaky Global ROS", CRIMSON),
        ("honest_ros_train_only", "Honest Train-Only ROS", AMBER),
        ("honest_real", "Honest Real Baseline", TEAL),
    ]
    for i, (reg, lbl, col) in enumerate(regimes):
        sub = cdf[cdf["regime"] == reg].set_index("model").reindex(models)
        vals = sub["f1_val_cutoff_mean"].to_numpy()
        errs = sub["f1_val_cutoff_std"].fillna(0).to_numpy()
        ax.bar(x + (i - 1) * w, vals, width=w, yerr=errs, capsize=2.5, color=col, alpha=0.9, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([_short_model(m) for m in models], fontsize=8)
    ax.set_ylabel("Out-of-Sample F1 (Val-Tuned Cutoff)")
    ax.set_title("B. Controlled Multi-Split Duplicate-Safe Audit")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=7.2, loc="upper right")

    fig.suptitle(f"{title} - Oversampling-Before-Split Data Leakage Audit", fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out)


# -------------------------------------------------------------------------------------
# FIG 4: LEAK-FREE VS LEAKY THRESHOLD CURVES
# -------------------------------------------------------------------------------------
def plot_threshold_curves(ds_results: Path, out: Path, title: str):
    p = ds_results / "threshold_cv/curves.csv"
    if not p.exists():
        return
    cdf = pd.read_csv(p)
    panels = [
        ("honest_kfold_real", "LightGBM", "A. Honest k-Fold CV (Untouched Real)"),
        ("honest_kfold_smote_in_fold", "LightGBM", "B. Honest k-Fold CV (SMOTE Inside Fold)"),
        ("leaky_kfold_smote_before_cv", "LightGBM", "C. Leaky Diagnostic (SMOTE Before CV)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), sharey=True)
    for ax, (reg, mod, ptitle) in zip(axes, panels):
        g = cdf[(cdf["regime"] == reg) & (cdf["model"] == mod)].sort_values("threshold")
        if len(g) == 0:
            ax.set_title(ptitle)
            continue
        t = g["threshold"].to_numpy()
        ax.plot(t, g["precision_cond_mean"], color=STEEL, lw=1.8, label="Precision (cond. >=1 pred)")
        ax.plot(t, g["recall_mean"], color=CRIMSON, lw=1.8, label="Recall")
        ax.plot(t, g["f1_mean"], color=TEAL, lw=2.1, label="F1 Score")
        ax.plot(t, g["queue_rate_mean"], color=SLATE, lw=1.2, ls=":", label="Flagged Queue Rate")
        best = g.loc[g["f1_mean"].idxmax()]
        ax.axvline(best["threshold"], color=TEAL, ls="--", lw=1.0, alpha=0.7)
        ax.scatter([best["threshold"]], [best["f1_mean"]], color=TEAL, s=26, zorder=5)
        ax.annotate(
            f"Best F1={best['f1_mean']:.3f}\n@ t={best['threshold']:.2f}",
            xy=(best["threshold"], best["f1_mean"]),
            xytext=(min(0.55, best["threshold"] + 0.08), min(0.88, best["f1_mean"] + 0.10)),
            fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, alpha=0.9),
        )
        ax.set_title(ptitle, fontsize=8.8)
        ax.set_xlabel("Decision Threshold t")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Metric Value / Queue Fraction")
    axes[0].legend(fontsize=6.8, loc="upper right")
    fig.suptitle(f"{title} - Leak-Free vs. Leaky Discriminant Threshold Calibration", fontsize=10.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out)


# -------------------------------------------------------------------------------------
# FIG 5: EXPLAINABILITY (TreeSHAP + PERMUTATION IMPORTANCE)
# -------------------------------------------------------------------------------------
def plot_explainability(ds_results: Path, out: Path, title: str):
    sp = ds_results / "explainability/shap_importance.csv"
    pp = ds_results / "explainability/permutation_importance.csv"
    if not sp.exists() or not pp.exists():
        return
    sdf = pd.read_csv(sp).head(15).iloc[::-1]
    pdf = pd.read_csv(pp).head(15).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    ax = axes[0]
    ax.barh(sdf["feature"], sdf["mean_abs_shap"], color=STEEL, height=0.65)
    ax.set_title("A. LightGBM Exact TreeSHAP (Mean |SHAP|)")
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    ax.tick_params(axis="y", labelsize=7.4)

    ax = axes[1]
    ax.barh(pdf["feature"], pdf["ap_drop_mean"], xerr=pdf["ap_drop_std"], capsize=2.5, color=TEAL, height=0.65)
    ax.axvline(0, color="#334155", lw=0.8)
    ax.set_title("B. Untouched-Test Permutation Importance (AP Drop)")
    ax.set_xlabel("Mean Decrease in Average Precision (+/- 1 SD)")
    ax.tick_params(axis="y", labelsize=7.4)

    fig.suptitle(f"{title} - Out-of-Sample Feature Explainability", fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out)


# -------------------------------------------------------------------------------------
# FIG 6: 4-PANEL SYNTHETIC GENERATOR FIDELITY SUITE
# -------------------------------------------------------------------------------------
def plot_generator_fidelity(ds_results: Path, out: Path, title: str):
    p = ds_results / "generators/fidelity_summary.csv"
    if not p.exists():
        return
    fdf = pd.read_csv(p)
    # Exclude CTGAN size-scaling variants from main generator fidelity chart for clarity
    main = fdf[~fdf["kind"].isin(["ctgan_size_uncond", "ctgan_size_prior"])].copy()
    if len(main) == 0:
        return
    main = main.sort_values("median_ks_num", ascending=True)
    labels = [_short_variant(v) for v in main["variant"]]
    y = np.arange(len(main))

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.2), sharey=True)
    specs = [
        ("median_ks_num", "A. Median Numeric KS (Lower = Better)", STEEL),
        ("boundary_clamp_pct", "B. Boundary-Clamping Rate (Lower = Better)", AMBER),
        ("corr_frob_err", "C. Correlation Frobenius Error (Lower = Better)", TEAL),
        ("c2st_auc", "D. 5-Fold C2ST ROC-AUC (0.50 = Indistinguishable)", CRIMSON),
    ]
    for ax, (col, stitle, color) in zip(axes.flat, specs):
        vals = main[col].fillna(0.0).to_numpy()
        bars = ax.barh(y, vals, color=color, alpha=0.88, height=0.62)
        ax.set_title(stitle, fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.8)
        if col == "c2st_auc":
            ax.axvline(0.5, color=TEAL, ls="--", lw=1.1, label="Ideal 0.50")
            ax.set_xlim(0.45, 1.08)
        for b, v in zip(bars, vals):
            ax.text(v + max(vals.max() * 0.015, 0.004), b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.0)
    fig.suptitle(f"{title} - Synthetic Minority-Class Fidelity Audit", fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out)


# -------------------------------------------------------------------------------------
# FIG 7: DOWNSTREAM BENCHMARK (CLASSICAL + NEURAL AP + PAIRED DELTA-AP)
# -------------------------------------------------------------------------------------
def plot_downstream_benchmark(ds_results: Path, out: Path, title: str):
    dp = ds_results / "generators/downstream_summary.csv"
    pp = ds_results / "generators/paired_delta_ap.csv"
    np_p = ds_results / "neural/neural_summary.csv"
    if not dp.exists() or not pp.exists():
        return
    ddf = pd.read_csv(dp)
    pdf = pd.read_csv(pp)
    main_d = ddf[~ddf["kind"].isin(["ctgan_size_uncond", "ctgan_size_prior"])].sort_values("ap_mean", ascending=True)
    main_p = pdf[~pdf["kind"].isin(["ctgan_size_uncond", "ctgan_size_prior"])].copy()
    main_p = main_p[main_p["variant"] != "real"].sort_values("delta_ap_mean", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))

    # Panel A: Mean Test AP across 4 classical models (+ real reference line)
    ax = axes[0]
    y = np.arange(len(main_d))
    colors = [NAVY if v == "real" else (TEAL if "diffusion_mlp" in v else STEEL) for v in main_d["variant"]]
    ax.barh(y, main_d["ap_mean"], xerr=main_d["ap_std"].fillna(0), capsize=2.5, color=colors, alpha=0.9, height=0.62)
    real_ap = float(main_d.loc[main_d["variant"] == "real", "ap_mean"].iloc[0]) if (main_d["variant"] == "real").any() else np.nan
    if np.isfinite(real_ap):
        ax.axvline(real_ap, color=NAVY, ls="--", lw=1.1, alpha=0.8, label=f"Real Baseline ({real_ap:.4f})")
        ax.legend(fontsize=7.3, loc="lower right")
    ax.set_yticks(y)
    ax.set_yticklabels([_short_variant(v) for v in main_d["variant"]], fontsize=7.8)
    ax.set_xlabel("Mean Out-of-Sample Average Precision (AP)")
    ax.set_title("A. Classical 4-Model Mean Test AP")

    # Panel B: Paired Delta AP vs Real Baseline
    ax = axes[1]
    if len(main_p):
        y2 = np.arange(len(main_p))
        c2 = [TEAL if v >= 0 else CRIMSON for v in main_p["delta_ap_mean"]]
        ax.barh(y2, main_p["delta_ap_mean"], xerr=main_p["delta_ap_std"].fillna(0), capsize=2.5, color=c2, alpha=0.88, height=0.62)
        ax.axvline(0.0, color="#1E293B", lw=1.0)
        ax.set_yticks(y2)
        ax.set_yticklabels([_short_variant(v) for v in main_p["variant"]], fontsize=7.8)
    ax.set_xlabel("Paired Delta AP vs. Real Baseline (+/- 1 SD)")
    ax.set_title("B. Paired Utility Change vs. Untouched Real Data")

    fig.suptitle(f"{title} - Downstream Synthetic Augmentation Utility", fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out)


# -------------------------------------------------------------------------------------
# FIG 8: CONTROLLED CTGAN SIZE SCALING (UNCONDITIONAL VS PRIOR-MATCHED)
# -------------------------------------------------------------------------------------
def plot_ctgan_size_scaling(ds_results: Path, out: Path, title: str):
    dp = ds_results / "generators/downstream_summary.csv"
    if not dp.exists():
        return
    ddf = pd.read_csv(dp)
    unc = ddf[ddf["kind"] == "ctgan_size_uncond"].sort_values("added_rows")
    pri = ddf[ddf["kind"] == "ctgan_size_prior"].sort_values("added_rows")
    base = ddf[ddf["variant"] == "real"]
    if len(unc) == 0 and len(pri) == 0:
        return

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6))
    for ax, col, ylabel, ptitle in [
        (axes[0], "ap_mean", "Mean Test AP", "A. Average Precision vs. Volume"),
        (axes[1], "roc_auc_mean", "Mean Test ROC-AUC", "B. ROC-AUC vs. Volume"),
        (axes[2], "f1_05_mean", "Mean F1 @ t=0.50", "C. Default-Threshold F1 vs. Volume"),
    ]:
        if len(base):
            bval = float(base[col].iloc[0])
            ax.axhline(bval, color=NAVY, ls="--", lw=1.2, label=f"Real (0 added): {bval:.3f}")
        if len(unc):
            ax.plot(unc["added_rows"], unc[col], marker="o", lw=1.9, color=CRIMSON, label="CTGAN Unconditional")
        if len(pri):
            ax.plot(pri["added_rows"], pri[col], marker="s", lw=1.9, color=TEAL, label="CTGAN Prior-Matched")
        ax.set_xlabel("Added Synthetic Rows")
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle, fontsize=8.8)
        ax.legend(fontsize=7.0)
    fig.suptitle(f"{title} - Controlled CTGAN Volume-Scaling Study (Drift vs. Prior Shift)", fontsize=10.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out)


# -------------------------------------------------------------------------------------
# FIG 9: CLASS-BALANCE CONTROLS
# -------------------------------------------------------------------------------------
def plot_balance_controls(ds_results: Path, out: Path, title: str):
    p = ds_results / "balance_control/all_balance_metrics.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    order = [c for c in ["baseline_real", "class_weight_balanced", "ros_train_only", "smote_train_only", "smotenc_train_only"] if c in df["control"].unique()]
    lbl_map = {
        "baseline_real": "Real Baseline",
        "class_weight_balanced": "Class Weight",
        "ros_train_only": "ROS (Train-Only)",
        "smote_train_only": "SMOTE (Train-Only)",
        "smotenc_train_only": "SMOTE-NC (Train-Only)",
    }
    models = sorted(df["model"].unique())
    x = np.arange(len(models))
    w = 0.8 / max(1, len(order))
    palette = [NAVY, TEAL, AMBER, CRIMSON]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0))
    for ax, metric, stitle in [
        (axes[0], "average_precision", "A. Out-of-Sample Average Precision (AP)"),
        (axes[1], "f1_val_cutoff", "B. Out-of-Sample F1 (Validation-Tuned Cutoff)"),
    ]:
        for i, ctrl in enumerate(order):
            sub = df[df["control"] == ctrl].groupby("model")[metric].agg(["mean", "std"]).reindex(models)
            ax.bar(
                x + (i - (len(order) - 1) / 2) * w,
                sub["mean"],
                width=w,
                yerr=sub["std"].fillna(0),
                capsize=2.0,
                color=palette[i % len(palette)],
                alpha=0.9,
                label=lbl_map.get(ctrl, ctrl),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([_short_model(m) for m in models], fontsize=8.2)
        ax.set_title(stitle)
        ax.set_ylabel(metric.replace("_", " ").title())
    axes[0].legend(fontsize=7.3, loc="lower right")
    fig.suptitle(f"{title} - Classical Class-Balance Controls (Zero-Leakage Multi-Split)", fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out)


def generate_all_figures(dataset_key: str, ds_results: Path, fig_dir: Path):
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    title = DATASET_SPECS[dataset_key].title
    plot_eda_overview(ds_results, fig_dir / "fig01_eda_overview.png", title)
    plot_corr_heatmap(ds_results, fig_dir / "fig02_correlation_heatmap.png", title)
    plot_leakage_audit(ds_results, fig_dir / "fig03_leakage_audit.png", title)
    plot_threshold_curves(ds_results, fig_dir / "fig04_threshold_curves.png", title)
    plot_explainability(ds_results, fig_dir / "fig05_explainability.png", title)
    plot_generator_fidelity(ds_results, fig_dir / "fig06_generator_fidelity.png", title)
    plot_downstream_benchmark(ds_results, fig_dir / "fig07_downstream_benchmark.png", title)
    plot_ctgan_size_scaling(ds_results, fig_dir / "fig08_ctgan_size_scaling.png", title)
    plot_balance_controls(ds_results, fig_dir / "fig09_balance_controls.png", title)
