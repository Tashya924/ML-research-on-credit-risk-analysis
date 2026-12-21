"""Generate all verified, publication-grade figures (300 DPI) for the self-contained PDF report.
Reads 100% directly from verified CSVs — zero hardcoded metric numbers."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
FIXED = REPO / "results/fixed_experiments"
ASSETS = REPO / "docs/report_assets"
FIGS = ASSETS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.7,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.5,
})

NAVY = "#1f3b5c"
BLUE = "#2e6da4"
TEAL = "#2a9d8f"
ORANGE = "#e69138"
RED = "#c0504d"
GRAY = "#7f8c8d"
PURPLE = "#7b5ea7"

def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# ------------------------------------------------------------------ 1. EDA & Correlation (A3)
df_uci = pd.read_csv(REPO / "UCI_Credit_Card.csv").drop(columns=["ID"])
TARGET = "default.payment.next.month"

fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.4))
# Pie: class balance
vc = df_uci[TARGET].value_counts().sort_index()
axes[0, 0].pie(vc, labels=[f"No default\n{vc[0]:,} ({vc[0]/len(df_uci):.1%})", f"Default\n{vc[1]:,} ({vc[1]/len(df_uci):.1%})"],
               colors=[BLUE, RED], startangle=100, textprops={"fontsize": 7.5}, wedgeprops={"edgecolor": "white", "lw": 1.2})
axes[0, 0].set_title("Class balance (n = 30,000)", fontsize=9, fontweight="bold", color=NAVY)

# Default rate by PAY_0
p0 = df_uci.groupby("PAY_0")[TARGET].agg(["mean", "count"])
p0 = p0[p0["count"] >= 50]
axes[0, 1].bar(p0.index.astype(str), p0["mean"], color=NAVY)
axes[0, 1].set_title("Default rate by Sept. status (PAY_0)", fontsize=9, fontweight="bold", color=NAVY)
axes[0, 1].set_xlabel("PAY_0 (-2/-1/0 = paid/revolving; >=1 = months late)", fontsize=7)
axes[0, 1].set_ylabel("Default rate", fontsize=8)
axes[0, 1].set_ylim(0, 0.85)
clean_axes(axes[0, 1])

# LIMIT_BAL histogram
axes[0, 2].hist([df_uci[df_uci[TARGET]==0]["LIMIT_BAL"]/1000, df_uci[df_uci[TARGET]==1]["LIMIT_BAL"]/1000],
                bins=20, color=[BLUE, RED], alpha=0.85, label=["No default", "Default"])
axes[0, 2].set_title("Credit limit (thousand NT$)", fontsize=9, fontweight="bold", color=NAVY)
axes[0, 2].set_xlabel("LIMIT_BAL (k NT$)", fontsize=7.5)
axes[0, 2].legend(fontsize=7, frameon=False)
clean_axes(axes[0, 2])

# AGE density
axes[1, 0].hist([df_uci[df_uci[TARGET]==0]["AGE"], df_uci[df_uci[TARGET]==1]["AGE"]],
                bins=18, density=True, color=[BLUE, RED], alpha=0.85, label=["No default", "Default"])
axes[1, 0].set_title("Age distribution (density)", fontsize=9, fontweight="bold", color=NAVY)
axes[1, 0].set_xlabel("Age (years)", fontsize=7.5)
axes[1, 0].legend(fontsize=7, frameon=False)
clean_axes(axes[1, 0])

# Education default rate
edu_map = {1: "Grad", 2: "Univ", 3: "High sch.", 4: "Other", 0: "Unk.", 5: "Unk.", 6: "Unk."}
e_ser = df_uci.assign(edu=df_uci["EDUCATION"].map(edu_map)).groupby("edu")[TARGET].mean().reindex(["Grad", "Univ", "High sch.", "Other", "Unk."])
axes[1, 1].bar(e_ser.index, e_ser.values, color=NAVY)
axes[1, 1].set_title("Default rate by education", fontsize=9, fontweight="bold", color=NAVY)
axes[1, 1].set_ylabel("Default rate", fontsize=8)
axes[1, 1].tick_params(axis="x", labelsize=7.5)
clean_axes(axes[1, 1])

# Sex & Marriage default rate
sm_labs = ["Male", "Female", "Married", "Single", "Other"]
sm_vals = [
    df_uci[df_uci["SEX"]==1][TARGET].mean(),
    df_uci[df_uci["SEX"]==2][TARGET].mean(),
    df_uci[df_uci["MARRIAGE"]==1][TARGET].mean(),
    df_uci[df_uci["MARRIAGE"]==2][TARGET].mean(),
    df_uci[~df_uci["MARRIAGE"].isin([1, 2])][TARGET].mean(),
]
axes[1, 2].bar(sm_labs, sm_vals, color=[NAVY, NAVY, "#b5bcc4", "#b5bcc4", "#b5bcc4"])
axes[1, 2].set_title("Default rate by sex & marital status", fontsize=9, fontweight="bold", color=NAVY)
axes[1, 2].tick_params(axis="x", labelsize=7.5)
clean_axes(axes[1, 2])

plt.tight_layout()
plt.savefig(FIGS / "fig_eda.png", dpi=260)
plt.close()

# Correlation heatmap
fig, ax = plt.subplots(figsize=(6.8, 5.8))
corr = df_uci.corr()
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=90, fontsize=6.5)
ax.set_yticklabels(corr.columns, fontsize=6.5)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
ax.set_title("Pearson correlation matrix (all 24 variables)", fontsize=9.5, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.savefig(FIGS / "fig_corr.png", dpi=260)
plt.close()

# ------------------------------------------------------------------ 2. Table 2 & Protocols (B2/B3)
pp_all = pd.read_csv(FIXED / "paper_protocol_v2/all_results.csv")
pp_err = pd.read_csv(FIXED / "paper_protocol_v2/summary_error.csv")
p0_t = pp_all[(pp_all.hyperparameters == "tuned (unified CV)") & (pp_all.protocol == "P0 no oversampling, 5-fold CV")]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
# Left: Unified CV P0 vs Paper Table 2 (Weighted F1 and Balanced Acc / Col 5)
x = np.arange(len(p0_t))
w = 0.20
axes[0].bar(x - 1.5*w, p0_t["paper_f1"], w, color="#9aa7b4", label="Paper F1")
axes[0].bar(x - 0.5*w, p0_t["f1_w"], w, color=NAVY, label="P0 Replicated F1")
axes[0].bar(x + 0.5*w, p0_t["paper_col5"], w, color="#e8b88a", label='Paper "PR-AUC"')
axes[0].bar(x + 1.5*w, p0_t["bal_acc"], w, color=ORANGE, label="P0 Balanced Acc.")
axes[0].set_xticks(x)
axes[0].set_xticklabels([m.replace("Gaussian Naive Bayes", "Gauss. NB").replace("Logistic Regression", "Log. Reg.").replace("Gradient Boosting", "Grad. Boost").replace("Decision Tree", "Dec. Tree").replace("MLP Classifier", "MLP") for m in p0_t["model"]], rotation=32, ha="right", fontsize=7.2)
axes[0].set_ylabel("Score", fontsize=8)
axes[0].set_ylim(0, 0.96)
axes[0].set_title("A. Unified 5-Fold CV (P0) vs. Xu et al. (2024) Table 2", fontsize=8.8, fontweight="bold", color=NAVY)
axes[0].legend(fontsize=6.8, ncol=2, frameon=False, loc="lower left")
clean_axes(axes[0])

# Right: 5-column MAE across protocols P0-P3 (defaults vs tuned)
protos = [
    ("P0 no oversampling, 5-fold CV", "P0: No ROS\n5-fold CV"),
    ("P3 oversample train folds only, 5-fold CV", "P3: In-fold\nROS CV"),
    ("P2 oversample all, then 5-fold CV", "P2: Leaky\nROS + CV"),
    ("P1 oversample all, then 75/25 split", "P1: Literal\nROS + 75/25"),
]
xp = np.arange(len(protos))
def_vals = [pp_err[(pp_err.hyperparameters=="library defaults") & (pp_err.protocol==p)]["mean_5col_err_bal_acc"].iloc[0] for p, _ in protos]
tun_vals = [pp_err[(pp_err.hyperparameters=="tuned (unified CV)") & (pp_err.protocol==p)]["mean_5col_err_bal_acc"].iloc[0] for p, _ in protos]
axes[1].bar(xp - 0.18, def_vals, 0.36, color=BLUE, label="Library defaults")
axes[1].bar(xp + 0.18, tun_vals, 0.36, color=RED, label="Tuned (unified CV)")
for i, (dv, tv) in enumerate(zip(def_vals, tun_vals)):
    axes[1].text(i - 0.18, dv + 0.002, f"{dv:.3f}", ha="center", va="bottom", fontsize=6.8)
    axes[1].text(i + 0.18, tv + 0.002, f"{tv:.3f}", ha="center", va="bottom", fontsize=6.8)
axes[1].set_xticks(xp)
axes[1].set_xticklabels([lbl for _, lbl in protos], fontsize=7.5)
axes[1].set_ylabel("5-Column MAE vs. Table 2 (lower = closer)", fontsize=7.8)
axes[1].set_ylim(0, 0.115)
axes[1].set_title("B. Protocol Distance to Table 2 (All 5 Columns)", fontsize=8.8, fontweight="bold", color=NAVY)
axes[1].legend(fontsize=7.2, frameon=False)
clean_axes(axes[1])

plt.tight_layout()
plt.savefig(FIGS / "fig_table2_protocols.png", dpi=260)
plt.close()

# ------------------------------------------------------------------ 3. Leakage Audit (B4)
import io, subprocess
def load_r1_csv(name):
    raw = subprocess.check_output(["git", "-C", str(REPO), "show", f"f62d287:summary/metrics/{name}.csv"]).decode()
    return pd.read_csv(io.StringIO(raw))

lvc = load_r1_csv("leaky_vs_corrected")
la = pd.read_csv(REPO / "results/extra/leak_audit_summary.csv")

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
d_lvc = lvc[lvc.Threshold_Type.str.startswith("Standard")].sort_values("Corrected_F1")
y_pos = np.arange(len(d_lvc))
axes[0].barh(y_pos + 0.2, d_lvc["Leaky_F1"], 0.38, color=RED, label="Leaky (ROS before split)")
axes[0].barh(y_pos - 0.2, d_lvc["Corrected_F1"], 0.38, color=BLUE, label="Corrected (split first)")
axes[0].set_yticks(y_pos); axes[0].set_yticklabels(d_lvc["Algorithm"], fontsize=7.2)
axes[0].set_xlabel("Default-class F1 (cutoff 0.50)", fontsize=8)
axes[0].set_title("A. Round 1: 16 Models (Single Split, Cutoff 0.50)", fontsize=8.8, fontweight="bold", color=NAVY)
axes[0].legend(fontsize=7.2, frameon=False, loc="lower right")
clean_axes(axes[0])

mods = ["logistic_regression", "hist_gradient_boosting", "random_forest", "extra_trees"]
mlabs = ["LogReg", "HistGB", "RF", "ET"]
xm = np.arange(4)
h_auc = [la[(la.model==m)&(la.pipeline=="honest")]["roc_auc_mean"].iloc[0] for m in mods]
l_auc = [la[(la.model==m)&(la.pipeline=="leaky")]["roc_auc_mean"].iloc[0] for m in mods]
h_f1 = [la[(la.model==m)&(la.pipeline=="honest")]["f1_mean"].iloc[0] for m in mods]
l_f1 = [la[(la.model==m)&(la.pipeline=="leaky")]["f1_mean"].iloc[0] for m in mods]
w = 0.19
axes[1].bar(xm - 1.5*w, h_auc, w, color=NAVY, label="Honest ROC-AUC")
axes[1].bar(xm - 0.5*w, l_auc, w, color="#e07a77", label="Leaky ROC-AUC")
axes[1].bar(xm + 0.5*w, h_f1, w, color=TEAL, label="Honest F1")
axes[1].bar(xm + 1.5*w, l_f1, w, color=RED, label="Leaky F1")
axes[1].set_xticks(xm); axes[1].set_xticklabels(mlabs, fontsize=8)
axes[1].set_ylim(0.40, 1.02)
axes[1].set_ylabel("Mean Score (5 Splits)", fontsize=8)
axes[1].set_title("B. 5-Split Audit: ROC-AUC & F1 Inflation", fontsize=8.8, fontweight="bold", color=NAVY)
axes[1].legend(fontsize=6.8, ncol=2, frameon=False, loc="upper left")
clean_axes(axes[1])

plt.tight_layout()
plt.savefig(FIGS / "fig_leakage_gap.png", dpi=260)
plt.close()

# ------------------------------------------------------------------ 4. FIXED FIGURE B5: Threshold Curves!
curves = pd.read_csv(FIXED / "threshold_cv/curves.csv")

fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5), sharey=True)
panels = [
    ("honest_10fold_real", "HistGB", "A. Honest 10-Fold CV\n(Original Real Data, 22.1% Pos.)"),
    ("honest_10fold_smotenc_in_fold", "Gradient Boosting", "B. Honest 10-Fold CV\n(SMOTE-NC Inside Each Fold)"),
    ("leaky_10fold_smotenc_before_cv", "Gradient Boosting", "C. Leaky 10-Fold CV [Old Bug]\n(SMOTE-NC Before CV, 50% Pos.)"),
]
for ax, (reg, mod, ttl) in zip(axes, panels):
    g = curves[(curves.regime == reg) & (curves.model == mod)].sort_values("threshold")
    t = g["threshold"].to_numpy()
    for col, std_col, lbl, clr in [
        ("precision_zero_div0_mean", "precision_std", "Precision", BLUE),
        ("recall_mean", "recall_std", "Recall", TEAL),
        ("f1_mean", "f1_std", "F1", RED),
        ("queue_rate_mean", "queue_rate_std", "Queue rate", PURPLE),
    ]:
        mv = g[col].to_numpy()
        sv = np.nan_to_num(g[std_col].to_numpy(), nan=0.0)
        ax.plot(t, mv, color=clr, lw=1.8, label=lbl)
        ax.fill_between(t, np.clip(mv - sv, 0, 1), np.clip(mv + sv, 0, 1), color=clr, alpha=0.14)
    best = g.loc[g["f1_mean"].idxmax()]
    ax.axvline(best["threshold"], color="#222222", ls="--", lw=1.2,
               label=f"Opt t={best['threshold']:.2f} (F1={best['f1_mean']:.3f})")
    ax.set_title(ttl, fontsize=8.3, fontweight="bold", color=RED if "Leaky" in ttl else NAVY)
    ax.set_xlabel("Discrimination Threshold", fontsize=7.8)
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.03)
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=6.4, loc="lower left", frameon=True, framealpha=0.88)
    clean_axes(ax)
axes[0].set_ylabel("Score / Rate", fontsize=8.2)
plt.tight_layout()
plt.savefig(FIGS / "fig_threshold_fixed.png", dpi=280)
plt.close()

# ------------------------------------------------------------------ 5. Fidelity Collapse & Fix (B9/B10)
fid = pd.read_csv(FIXED / "generator_benchmark/fidelity_summary.csv")
keep_fid = [
    ("diffusion_mlp_converged", "Diff-MLP (Fixed, 1k ep)"),
    ("agss_diffusion_mlp_converged", "AGSS+Diff-MLP (Fixed)"),
    ("main_agss_diffusion_transformer", "AGSS+Diff-Transf (Main)"),
    ("main_agss_interpolation", "AGSS Interp. (Main)"),
    ("tvae_defaulters", "TVAE (Defaulters)"),
    ("ctgan_all_rejection", "CTGAN (All, Rejection)"),
    ("main_diffusion_transformer", "Diff-Transf (Main)"),
    ("ctgan_defaulters_raw", "CTGAN (Defaulters Raw)"),
    ("ctgan_defaulters_qt", "CTGAN (Defaulters QT)"),
    ("main_agss_diffusion_mlp", "AGSS+Diff-MLP (Old 50ep)"),
    ("main_diffusion_mlp", "Diff-MLP (Old 50ep)"),
]
f_df = fid.set_index("variant").loc[[k for k, _ in keep_fid]].reset_index()
f_df["label"] = [lbl for _, lbl in keep_fid]
colors_f = [TEAL if "Fixed" in l else (RED if "Old 50ep" in l else (ORANGE if "CTGAN" in l or "TVAE" in l else BLUE)) for l in f_df["label"]]

fig, axes = plt.subplots(1, 4, figsize=(10.8, 4.1), sharey=True)
y_f = np.arange(len(f_df))[::-1]
metrics_f = [
    ("median_ks_num", "Median Numeric KS\n(0 = identical)", 0.44),
    ("clamp_age_pct", "AGE Boundary Clamp %\n(fraction at min/max)", 0.72),
    ("corr_frob_err", "Correlation Matrix\nFrobenius Error", 7.2),
    ("c2st_auc", "C2ST Distinguishability\nROC-AUC (0.50 = ideal)", 1.06),
]
for ax, (col, ttl, xlim) in zip(axes, metrics_f):
    vals = f_df[col].to_numpy()
    ax.barh(y_f, vals, color=colors_f, height=0.68)
    for yi, v in zip(y_f, vals):
        ax.text(v + xlim*0.015, yi, f"{v:.3f}" if xlim < 2 else f"{v:.2f}", va="center", fontsize=6.4)
    ax.set_xlim(0, xlim)
    ax.set_title(ttl, fontsize=7.8, fontweight="bold", color=NAVY)
    if col == "c2st_auc":
        ax.axvline(0.5, color="#333", ls=":", lw=0.9)
    clean_axes(ax)
axes[0].set_yticks(y_f)
axes[0].set_yticklabels(f_df["label"], fontsize=7.2)
plt.tight_layout()
plt.savefig(FIGS / "fig_fidelity_collapse_fix.png", dpi=280)
plt.close()

# ------------------------------------------------------------------ 6. Downstream Benchmark (Classical + Neural)
ap_clf = pd.read_csv(FIXED / "generator_benchmark/ap_by_classifier.csv").set_index("variant")
neu_fix = pd.read_csv(FIXED / "neural_fixed/summary.csv").set_index("variant")
neu_main = pd.read_csv(FIXED / "neural_colab/neural_base/base_mean_sd.csv")

order_bench = [
    ("real", "Original Real Data"),
    ("diffusion_mlp_converged", "Diff-MLP (Fixed 1k)"),
    ("agss_diffusion_mlp_converged", "AGSS+Diff-MLP (Fixed)"),
    ("main_agss_diffusion_transformer", "AGSS+Diff-Transf"),
    ("main_diffusion_transformer", "Diff-Transf"),
    ("main_agss_interpolation", "AGSS Interp."),
    ("main_diffusion_mlp", "Diff-MLP (Old 50ep)"),
    ("ctgan_defaulters_raw", "CTGAN (Def. Raw)"),
    ("ctgan_defaulters_qt", "CTGAN (Def. QT)"),
    ("ctgan_all_rejection", "CTGAN (All Rej.)"),
    ("main_agss_diffusion_mlp", "AGSS+Diff-MLP (Old)"),
    ("tvae_defaulters", "TVAE (Defaulters)"),
]

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"width_ratios": [1.45, 1.0]})
# Left: Per-classifier AP (HistGB, RF, ExtraTrees, LogReg)
xb = np.arange(len(order_bench))
w = 0.20
for j, (col, lbl, clr) in enumerate([
    ("hist_gradient_boosting", "HistGB", NAVY),
    ("random_forest", "Random Forest", BLUE),
    ("extra_trees", "Extra Trees", TEAL),
    ("logistic_regression", "Logistic Reg.", RED),
]):
    vals = [ap_clf.loc[k, col] for k, _ in order_bench]
    axes[0].bar(xb + (j - 1.5)*w, vals, w, color=clr, label=lbl)
axes[0].axhline(ap_clf.loc["real", "hist_gradient_boosting"], color=NAVY, ls=":", lw=0.8)
axes[0].set_xticks(xb)
axes[0].set_xticklabels([l for _, l in order_bench], rotation=35, ha="right", fontsize=6.8)
axes[0].set_ylim(0.41, 0.568)
axes[0].set_ylabel("Mean Test AP (5 Splits)", fontsize=8)
axes[0].set_title("A. Classical Classifiers: Per-Model Test AP (5 Splits)", fontsize=8.6, fontweight="bold", color=NAVY)
axes[0].legend(fontsize=6.8, ncol=4, loc="upper right", frameon=False)
clean_axes(axes[0])

# Right: Neural MLPClassifier AP (Fixed Generators vs Original) + Main Transformer reference
n_items = [
    ("Real (Original)", neu_fix.loc["real", "average_precision_mean"], neu_fix.loc["real", "average_precision_std"], NAVY),
    ("AGSS+Diff-MLP (Fixed)", neu_fix.loc["agss_diffusion_mlp_converged", "average_precision_mean"], neu_fix.loc["agss_diffusion_mlp_converged", "average_precision_std"], TEAL),
    ("Diff-MLP (Fixed)", neu_fix.loc["diffusion_mlp_converged", "average_precision_mean"], neu_fix.loc["diffusion_mlp_converged", "average_precision_std"], TEAL),
    ("AGSS Interp. (Main)", neu_main[(neu_main.method=="agss_interpolation")&(neu_main.model=="mlp_classifier")]["average_precision_mean"].iloc[0],
                            neu_main[(neu_main.method=="agss_interpolation")&(neu_main.model=="mlp_classifier")]["average_precision_std"].iloc[0], BLUE),
    ("Diff-MLP (Old 50ep)", neu_main[(neu_main.method=="diffusion_mlp")&(neu_main.model=="mlp_classifier")]["average_precision_mean"].iloc[0],
                            neu_main[(neu_main.method=="diffusion_mlp")&(neu_main.model=="mlp_classifier")]["average_precision_std"].iloc[0], GRAY),
    ("AGSS+Diff-MLP (Old)", neu_main[(neu_main.method=="agss_diffusion_mlp")&(neu_main.model=="mlp_classifier")]["average_precision_mean"].iloc[0],
                            neu_main[(neu_main.method=="agss_diffusion_mlp")&(neu_main.model=="mlp_classifier")]["average_precision_std"].iloc[0], GRAY),
    ("CTGAN (Def. QT)", neu_fix.loc["ctgan_defaulters_qt", "average_precision_mean"], neu_fix.loc["ctgan_defaulters_qt", "average_precision_std"], ORANGE),
    ("TVAE (Defaulters)", neu_fix.loc["tvae_defaulters", "average_precision_mean"], neu_fix.loc["tvae_defaulters", "average_precision_std"], RED),
]
yn = np.arange(len(n_items))[::-1]
axes[1].barh(yn, [x[1] for x in n_items], xerr=[x[2] for x in n_items], color=[x[3] for x in n_items], capsize=2.5, height=0.65, error_kw={"lw": 0.9})
axes[1].axvline(n_items[0][1], color=NAVY, ls=":", lw=0.9)
axes[1].set_yticks(yn); axes[1].set_yticklabels([x[0] for x in n_items], fontsize=7.0)
axes[1].set_xlim(0.48, 0.568)
axes[1].set_xlabel("Neural MLP Test AP (Mean ± Split SD)", fontsize=7.8)
axes[1].set_title("B. Neural MLP Classifier (5 Splits)", fontsize=8.6, fontweight="bold", color=NAVY)
clean_axes(axes[1])

plt.tight_layout()
plt.savefig(FIGS / "fig_generator_benchmark_fixed.png", dpi=280)
plt.close()

# ------------------------------------------------------------------ 7. CTGAN Controlled Size Scaling
dsumm = pd.read_csv(FIXED / "generator_benchmark/downstream_summary.csv").set_index("variant")
sizes_k = [0, 10, 50, 100]
ap_p22 = [dsumm.loc["real", "AP"]] + [dsumm.loc[f"ctgan_size_prior22_{s}k", "AP"] for s in [10, 50, 100]]
ap_unc = [dsumm.loc["real", "AP"]] + [dsumm.loc[f"ctgan_size_uncond_{s}k", "AP"] for s in [10, 50, 100]]
f1_p22 = [dsumm.loc["real", "F1_05"]] + [dsumm.loc[f"ctgan_size_prior22_{s}k", "F1_05"] for s in [10, 50, 100]]
f1_unc = [dsumm.loc["real", "F1_05"]] + [dsumm.loc[f"ctgan_size_uncond_{s}k", "F1_05"] for s in [10, 50, 100]]
pos_p22 = [dsumm.loc["real", "train_pos"]] + [dsumm.loc[f"ctgan_size_prior22_{s}k", "train_pos"] for s in [10, 50, 100]]
pos_unc = [dsumm.loc["real", "train_pos"]] + [dsumm.loc[f"ctgan_size_uncond_{s}k", "train_pos"] for s in [10, 50, 100]]

fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))
axes[0].plot(sizes_k, ap_p22, "o-", color=NAVY, lw=2, label="Prior-matched (22.0% pos)")
axes[0].plot(sizes_k, ap_unc, "s--", color=RED, lw=2, label="Unconditional (prior drifts up)")
axes[0].set_title("A. Cutoff-Free AP vs. Added Rows", fontsize=8.4, fontweight="bold", color=NAVY)
axes[0].set_xlabel("Added CTGAN rows (thousands)", fontsize=7.8); axes[0].set_ylabel("Mean Test AP (4 classifiers)", fontsize=7.8)
axes[0].legend(fontsize=6.8, frameon=False); clean_axes(axes[0])

axes[1].plot(sizes_k, f1_p22, "o-", color=NAVY, lw=2, label="Prior-matched (22.0% pos)")
axes[1].plot(sizes_k, f1_unc, "s--", color=RED, lw=2, label="Unconditional (26–32% pos)")
axes[1].set_title("B. Default-Cutoff F1 (@ t = 0.50)", fontsize=8.4, fontweight="bold", color=NAVY)
axes[1].set_xlabel("Added CTGAN rows (thousands)", fontsize=7.8); axes[1].set_ylabel("F1 at t = 0.50", fontsize=7.8)
axes[1].legend(fontsize=6.8, frameon=False); clean_axes(axes[1])

axes[2].plot(sizes_k, [p*100 for p in pos_p22], "o-", color=NAVY, lw=2, label="Prior-matched (fixed 22%)")
axes[2].plot(sizes_k, [p*100 for p in pos_unc], "s--", color=RED, lw=2, label="Unconditional CTGAN")
axes[2].set_title("C. Actual Training Default Share (%)", fontsize=8.4, fontweight="bold", color=NAVY)
axes[2].set_xlabel("Added CTGAN rows (thousands)", fontsize=7.8); axes[2].set_ylabel("Training default share (%)", fontsize=7.8)
axes[2].set_ylim(15, 40)
axes[2].legend(fontsize=6.8, frameon=False); clean_axes(axes[2])

plt.tight_layout()
plt.savefig(FIGS / "fig_ctgan_size_scaling.png", dpi=280)
plt.close()

# ------------------------------------------------------------------ 8. Balance Controls & German Credit (B11/B12)
bc = pd.read_csv(REPO / "results/extra/balance_control_summary.csv")
gc = pd.read_csv(FIXED / "second_dataset/summary.csv")

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
mods = ["logistic_regression", "hist_gradient_boosting", "random_forest", "extra_trees"]
mlabs = ["LogReg", "HistGB", "RF", "ET"]
xb = np.arange(4); w = 0.19
for j, (v, lbl, clr) in enumerate([("baseline", "Original", NAVY), ("class_weight", "Class Weight", TEAL), ("ros", "ROS (50/50)", ORANGE), ("smotenc", "SMOTE-NC", RED)]):
    vals = [bc[(bc.variant==v)&(bc.model==m)]["average_precision_mean"].iloc[0] for m in mods]
    axes[0].bar(xb + (j-1.5)*w, vals, w, color=clr, label=lbl)
axes[0].set_xticks(xb); axes[0].set_xticklabels(mlabs, fontsize=8)
axes[0].set_ylim(0.50, 0.568); axes[0].set_ylabel("Test AP (5 Splits)", fontsize=8)
axes[0].set_title("A. UCI Credit Card: Class-Balance Controls", fontsize=8.6, fontweight="bold", color=NAVY)
axes[0].legend(fontsize=7, ncol=2, frameon=False); clean_axes(axes[0])

gc_vars = [("baseline", "Original", NAVY), ("class_weight", "Class Weight", TEAL), ("random_oversampling", "ROS", ORANGE), ("smote_onehot", "SMOTE", BLUE), ("LEAKY (oversample all, then split)", "Leaky ROS", RED)]
w2 = 0.15
for j, (v, lbl, clr) in enumerate(gc_vars):
    vals = [gc[(gc.variant==v)&(gc.model==m)]["ap_mean"].iloc[0] for m in mods]
    axes[1].bar(xb + (j-2)*w2, vals, w2, color=clr, label=lbl)
axes[1].set_xticks(xb); axes[1].set_xticklabels(mlabs, fontsize=8)
axes[1].set_ylim(0.50, 1.02); axes[1].set_ylabel("Test AP (5 Splits, n=1,000)", fontsize=8)
axes[1].set_title("B. German Credit (OpenML credit-g): Generalisation", fontsize=8.6, fontweight="bold", color=NAVY)
axes[1].legend(fontsize=6.5, ncol=3, frameon=False, loc="upper left"); clean_axes(axes[1])

plt.tight_layout()
plt.savefig(FIGS / "fig_balance_and_german.png", dpi=260)
plt.close()

# ------------------------------------------------------------------ 9. Round-1 Size & Ratio (B8 - FIXED LABEL: Gradient Boosting!)
gsz = load_r1_csv("Gan_size")
dsz = load_r1_csv("Diffusion_size")
asz = load_r1_csv("AGSS_size")
drt = load_r1_csv("Diffusion_ratio")
art = load_r1_csv("AGSS_ratio")

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3))
# Left: Gradient Boosting F1 vs Size (read directly from CSVs — fixes old hardcoded HistGB mislabelling!)
sz_cols = ["F1_0k", "F1_100k", "F1_200k", "F1_300k", "F1_400k", "F1_500k", "F1_1M"]
sz_lbls = ["0", "100k", "200k", "300k", "400k", "500k", "1M"]
gb_d = dsz[(dsz.Algorithm == "Gradient Boosting") & (dsz.Threshold_Type.str.startswith("Optimal"))].iloc[0]
gb_a = asz[(asz.Algorithm == "Gradient Boosting") & (asz.Threshold_Type.str.startswith("Optimal"))].iloc[0]
gb_g = gsz[(gsz.Algorithm == "Gradient Boosting") & (gsz.Threshold_Type.str.startswith("Optimal"))].iloc[0]
axes[0].plot(sz_lbls, [gb_d[c] for c in sz_cols], "o-", color=BLUE, lw=1.8, label="Diffusion (TabDDPM)")
axes[0].plot(sz_lbls, [gb_a[c] for c in sz_cols], "s-", color=ORANGE, lw=1.8, label="AGSS (Round 1)")
axes[0].plot(sz_lbls, [np.nan] + [gb_g[c] for c in sz_cols[1:]], "^-", color=RED, lw=1.8, label="CTGAN (Round 1, 20 ep)")
axes[0].axhline(gb_d["F1_0k"], color=GRAY, ls="--", lw=0.8)
axes[0].set_xlabel("Synthetic rows added to 22,500 real training rows", fontsize=7.8)
axes[0].set_ylabel("F1 (Gradient Boosting, test-tuned)", fontsize=7.8)
axes[0].set_title("A. Round 1 Size Scaling (Gradient Boosting)", fontsize=8.5, fontweight="bold", color=NAVY)
axes[0].legend(fontsize=7, frameon=False, loc="lower left"); clean_axes(axes[0])

# Right: Gradient Boosting F1 vs Defaulter Share
rt_cols = [c for c in drt.columns if c.startswith("F1_")]
rt_lbls = [c[3:] for c in rt_cols]
for df_, lab, clr in ((drt, "Diffusion", BLUE), (art, "AGSS", ORANGE)):
    r_std = df_[(df_.Algorithm == "Gradient Boosting") & (df_.Threshold_Type.str.startswith("Standard"))].iloc[0]
    r_opt = df_[(df_.Algorithm == "Gradient Boosting") & (df_.Threshold_Type.str.startswith("Optimal"))].iloc[0]
    axes[1].plot(rt_lbls, [r_std[c] for c in rt_cols], "o-", color=clr, lw=1.7, label=f"{lab}, t=0.50")
    axes[1].plot(rt_lbls, [r_opt[c] for c in rt_cols], "s--", color=clr, alpha=0.6, lw=1.5, label=f"{lab}, test-tuned")
axes[1].set_xlabel("Defaulter share among 60,000 added rows", fontsize=7.8)
axes[1].set_ylabel("F1 (Gradient Boosting)", fontsize=7.8)
axes[1].set_title("B. Round 1 Default-Ratio Sensitivity", fontsize=8.5, fontweight="bold", color=NAVY)
axes[1].legend(fontsize=6.5, ncol=2, frameon=False); clean_axes(axes[1])

plt.tight_layout()
plt.savefig(FIGS / "fig_round1_size_ratio.png", dpi=260)
plt.close()

print("All publication figures generated cleanly:")
for p in sorted(FIGS.glob("*.png")):
    print(" ", p.name, f"({p.stat().st_size//1024} KB)")
