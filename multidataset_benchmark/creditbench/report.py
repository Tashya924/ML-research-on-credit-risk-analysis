"""Self-contained, CSV-driven publication PDF report generator (one complete PDF per dataset)
plus cross-dataset comparative summary compiler."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.platypus import (
    CondPageBreak,
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .config import DATASET_SPECS, RunConfig

# Visual Design Tokens (matching our verified UCI publication report)
C_NAVY = colors.HexColor("#1B365D")
C_STEEL = colors.HexColor("#2B5C8F")
C_TEAL = colors.HexColor("#1F8A70")
C_CRIMSON = colors.HexColor("#B91C1C")
C_SLATE = colors.HexColor("#334155")
C_MUTED = colors.HexColor("#64748B")
C_LIGHT = colors.HexColor("#F1F5F9")
C_ALT = colors.HexColor("#F8FAFC")
C_BORDER = colors.HexColor("#CBD5E1")
C_CALLOUT = colors.HexColor("#EFF6FF")


def _clean_text(s: Any) -> str:
    """Sanitizes Unicode symbols for ReportLab built-in Helvetica Type1 font."""
    txt = str(s)
    repl = {
        "±": "+/-",
        "×": "x",
        "−": "-",
        "–": "-",
        "—": "-",
        "Δ": "delta ",
        "→": "->",
        "≥": ">=",
        "≤": "<=",
        "≈": "~",
        "“": '"',
        "”": '"',
        "’": "'",
        "‘": "'",
        "•": "*",
    }
    for k, v in repl.items():
        txt = txt.replace(k, v)
    return txt


def _fmt(v: Any, digits: int = 4) -> str:
    try:
        fv = float(v)
        if np.isnan(fv):
            return "N/A"
        return f"{fv:.{digits}f}"
    except Exception:
        return _clean_text(v)


def _make_styles():
    base = getSampleStyleSheet()
    return {
        "banner_title": ParagraphStyle(
            "BannerTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17.5,
            leading=21, textColor=colors.white, alignment=TA_LEFT, spaceAfter=4,
        ),
        "banner_sub": ParagraphStyle(
            "BannerSub", parent=base["Normal"], fontName="Helvetica", fontSize=9.5,
            leading=13, textColor=colors.HexColor("#DBEAFE"), alignment=TA_LEFT,
        ),
        "part": ParagraphStyle(
            "PartHeading", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=13,
            leading=16, textColor=C_NAVY, spaceBefore=10, spaceAfter=4, keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5,
            leading=13.5, textColor=C_STEEL, spaceBefore=9, spaceAfter=3, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica", fontSize=8.7,
            leading=12.4, textColor=C_SLATE, alignment=TA_JUSTIFY, spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"], fontName="Helvetica", fontSize=8.5,
            leading=11.8, textColor=C_SLATE, leftIndent=12, bulletIndent=4, spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.8,
            leading=10.5, textColor=C_MUTED, alignment=TA_CENTER, spaceBefore=2, spaceAfter=7,
        ),
        "callout": ParagraphStyle(
            "Callout", parent=base["Normal"], fontName="Helvetica", fontSize=8.5,
            leading=12, textColor=C_NAVY, spaceAfter=2,
        ),
        "th": ParagraphStyle(
            "TH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.5,
            leading=9.5, textColor=colors.white, alignment=TA_CENTER,
        ),
        "td": ParagraphStyle(
            "TD", parent=base["Normal"], fontName="Helvetica", fontSize=7.4,
            leading=9.4, textColor=C_SLATE, alignment=TA_CENTER,
        ),
        "td_l": ParagraphStyle(
            "TDL", parent=base["Normal"], fontName="Helvetica", fontSize=7.4,
            leading=9.4, textColor=C_SLATE, alignment=TA_LEFT,
        ),
        "code": ParagraphStyle(
            "Code", parent=base["Normal"], fontName="Courier", fontSize=7.4,
            leading=10.0, textColor=C_NAVY, backColor=C_LIGHT, leftIndent=6, rightIndent=6,
            spaceBefore=3, spaceAfter=5,
        ),
    }


def _styled_table(headers: list[str], rows: list[list[str]], col_widths: list[float], st: dict, left_cols=(0,)):
    data = [[Paragraph(_clean_text(h), st["th"]) for h in headers]]
    for r in rows:
        data.append(
            [
                Paragraph(_clean_text(cell), st["td_l"] if j in left_cols else st["td"])
                for j, cell in enumerate(r)
            ]
        )
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.35, C_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _embed_figure(path: Path, caption: str, st: dict, max_w: float = 6.9 * inch, max_h: float = 4.2 * inch):
    if not path.exists():
        return []
    with PILImage.open(path) as im:
        w, h = im.size
    aspect = h / max(1, w)
    draw_w = max_w
    draw_h = draw_w * aspect
    if draw_h > max_h:
        draw_h = max_h
        draw_w = draw_h / max(aspect, 1e-6)
    img = Image(str(path), width=draw_w, height=draw_h)
    return [KeepTogether([img, Paragraph(_clean_text(caption), st["caption"])])]


def _part_header(title: str, st: dict):
    return [
        CondPageBreak(5.5 * cm),
        Paragraph(_clean_text(title), st["part"]),
        HRFlowable(width="100%", thickness=1.1, color=C_STEEL, spaceBefore=0, spaceAfter=6),
    ]


def _read_csv_safe(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def build_dataset_pdf(
    dataset_key: str,
    ds_results: Path,
    fig_dir: Path,
    pdf_path: Path,
    cfg: RunConfig,
):
    spec = DATASET_SPECS[dataset_key]
    st = _make_styles()
    prof = json.loads((ds_results / "eda/profile.json").read_text()) if (ds_results / "eda/profile.json").exists() else {}

    broad_df = _read_csv_safe(ds_results / "leak_audit/broad_10model_leak.csv")
    ctrl_df = _read_csv_safe(ds_results / "leak_audit/controlled_5split_summary.csv")
    thr_df = _read_csv_safe(ds_results / "threshold_cv/summary.csv")
    shap_df = _read_csv_safe(ds_results / "explainability/shap_importance.csv")
    perm_df = _read_csv_safe(ds_results / "explainability/permutation_importance.csv")
    bal_df = _read_csv_safe(ds_results / "balance_control/balance_summary.csv")
    fid_df = _read_csv_safe(ds_results / "generators/fidelity_summary.csv")
    down_df = _read_csv_safe(ds_results / "generators/downstream_summary.csv")
    pair_df = _read_csv_safe(ds_results / "generators/paired_delta_ap.csv")
    piv_df = _read_csv_safe(ds_results / "generators/ap_by_classifier.csv")
    neu_df = _read_csv_safe(ds_results / "neural/neural_summary.csv")
    tune_df = _read_csv_safe(ds_results / "neural/neural_tuning_grid.csv")
    miss_df = _read_csv_safe(ds_results / "eda/missingness.csv")

    E = []
    W = 7.0 * inch

    # =========================================================================
    # HEADER BANNER
    # =========================================================================
    today = datetime.date.today().isoformat()
    banner_tbl = Table(
        [
            [Paragraph(_clean_text(f"Leak-Free Credit & Fraud Risk Benchmark: {spec.title}"), st["banner_title"])],
            [
                Paragraph(
                    _clean_text(
                        f"Self-Contained Methodological & Experimental Report | Run Mode: {cfg.mode.upper()} "
                        f"({len(cfg.seeds)} Duplicate-Safe Splits) | Generated: {today}"
                    ),
                    st["banner_sub"],
                )
            ],
        ],
        colWidths=[W],
    )
    banner_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), C_NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
            ]
        )
    )
    E.append(banner_tbl)
    E.append(Spacer(1, 8))

    # =========================================================================
    # EXECUTIVE SUMMARY
    # =========================================================================
    real_ap = float(down_df.loc[down_df["variant"] == "real", "ap_mean"].iloc[0]) if len(down_df) and (down_df["variant"] == "real").any() else np.nan
    real_auc = float(down_df.loc[down_df["variant"] == "real", "roc_auc_mean"].iloc[0]) if len(down_df) and (down_df["variant"] == "real").any() else np.nan
    real_f1 = float(down_df.loc[down_df["variant"] == "real", "f1_val_mean"].iloc[0]) if len(down_df) and (down_df["variant"] == "real").any() else np.nan

    non_real_gen = down_df[~down_df["kind"].isin(["baseline", "ctgan_size_uncond", "ctgan_size_prior"])] if len(down_df) else pd.DataFrame()
    best_gen_name = str(non_real_gen.iloc[0]["variant"]) if len(non_real_gen) else "N/A"
    best_gen_ap = float(non_real_gen.iloc[0]["ap_mean"]) if len(non_real_gen) else np.nan
    main_fid_exec = fid_df[~fid_df["kind"].isin(["ctgan_size_uncond", "ctgan_size_prior"])] if len(fid_df) else pd.DataFrame()
    best_fid_name = str(main_fid_exec.iloc[0]["variant"]) if len(main_fid_exec) else "N/A"
    best_fid_ks = float(main_fid_exec.iloc[0]["median_ks_num"]) if len(main_fid_exec) else np.nan

    max_leak_infl = float(broad_df["f1_inflation_vs_honest_ros"].max()) if len(broad_df) else np.nan
    max_leak_model = str(broad_df.loc[broad_df["f1_inflation_vs_honest_ros"].idxmax(), "model"]) if len(broad_df) else "N/A"

    exec_lines = [
        f"<b>1. Dataset Scope:</b> {spec.title} ({prof.get('rows_used', 0):,} evaluated rows from {prof.get('raw_rows', 0):,} raw records; "
        f"{prof.get('n_features', 0)} predictors [{prof.get('n_numeric', 0)} numeric, {prof.get('n_categorical', 0)} categorical]; "
        f"{prof.get('positive_rate', 0.0)*100:.3f}% positive prevalence, imbalance {prof.get('imbalance_ratio', 0)}:1).",
        f"<b>2. Data-Leakage Quantification:</b> Oversampling before splitting artificially inflates positive-class F1 by up to "
        f"+{_fmt(max_leak_infl, 3)} ({max_leak_model}) relative to identical train-only resampling evaluated on untouched test data.",
        f"<b>3. Honest Benchmark Ceiling:</b> Across {len(cfg.seeds)} duplicate-safe 60/20/20 splits and 4 classical classifiers, "
        f"untouched real data achieves mean AP = {_fmt(real_ap)}, ROC-AUC = {_fmt(real_auc)}, and validation-tuned F1 = {_fmt(real_f1)}.",
        f"<b>4. Synthetic Generation Verdict:</b> Best-fidelity generator is <b>{best_fid_name}</b> (median numeric KS = {_fmt(best_fid_ks, 3)}); "
        f"highest downstream synthetic AP is <b>{best_gen_name}</b> (AP = {_fmt(best_gen_ap)}, delta AP = {_fmt(best_gen_ap - real_ap)} vs. real).",
        "<b>5. Decision-Threshold Calibration:</b> Moving the probability cutoff on untouched data improves operational F1 without synthetic noise; "
        "apparent precision spikes near t >= 0.90 reflect tiny flagged queues rather than superior calibration.",
    ]
    callout_tbl = Table(
        [[Paragraph("<br/>".join(_clean_text(x) for x in exec_lines), st["callout"])]],
        colWidths=[W],
    )
    callout_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), C_CALLOUT),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, C_STEEL),
                ("BOX", (0, 0), (-1, -1), 0.4, C_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    E.append(callout_tbl)
    E.append(Spacer(1, 8))

    # =========================================================================
    # PART A: DATASET, EDA & METHODOLOGY
    # =========================================================================
    E += _part_header("PART A: Dataset Profile, Exploratory Analysis & Leak-Free Protocol", st)
    E.append(Paragraph(_clean_text(f"{spec.description} Official Kaggle source: {spec.kaggle_url}."), st["body"]))
    E.append(
        Paragraph(
            _clean_text(
                "All primary benchmarks use duplicate-safe StratifiedGroupKFold 60/20/20 splits across fixed seeds "
                f"{list(cfg.seeds)}, hashing full predictor vectors so identical rows never span train, validation, and test. "
                "Median imputation, standardization, one-hot encoding, QuantileTransformer scaling, DBSCAN clustering, synthetic "
                "generators, and F1-optimal probability cutoffs (grid 0.05 to 0.95, step 0.01) are fit strictly on training "
                "or validation partitions, leaving every test partition 100% untouched."
            ),
            st["body"],
        )
    )

    prof_rows = [
        ["Dataset Key / Source", f"{spec.key} ({spec.kaggle_slug})"],
        ["Evaluated Rows / Raw Rows", f"{prof.get('rows_used', 0):,} / {prof.get('raw_rows', 0):,}"],
        ["Features (Numeric / Categorical)", f"{prof.get('n_features', 0)} ({prof.get('n_numeric', 0)} num / {prof.get('n_categorical', 0)} cat)"],
        ["Positive / Negative Records", f"{prof.get('n_positive', 0):,} ({prof.get('positive_rate', 0)*100:.3f}%) / {prof.get('n_negative', 0):,}"],
        ["Missing Cells / Columns with NaN", f"{prof.get('missing_cells', 0):,} ({prof.get('missing_cell_pct', 0):.3f}%) / {prof.get('cols_with_missing', 0)} cols"],
        ["Exact Duplicate Feature Rows / Groups", f"{prof.get('duplicate_feature_rows', 0):,} rows in {prof.get('duplicate_feature_groups', 0):,} groups"],
    ]
    E.append(_styled_table(["Dataset Property", "Measured Value"], prof_rows, [2.7 * inch, 4.3 * inch], st, left_cols=(0, 1)))
    E.append(Spacer(1, 6))
    E += _embed_figure(fig_dir / "fig01_eda_overview.png", "Figure A1. Target class balance, missing-value profile, and top-10 numeric correlations with target.", st)
    E += _embed_figure(fig_dir / "fig02_correlation_heatmap.png", "Figure A2. Correlation matrix of the top-20 target-correlated numeric predictors and target.", st, max_h=3.9 * inch)

    if len(miss_df) and (miss_df["missing_count"] > 0).any():
        E.append(Paragraph("Top Missing-Value Columns (Imputed Strictly Inside Training Folds)", st["h2"]))
        mtop = miss_df[miss_df["missing_count"] > 0].head(10)
        mrows = [[r["feature"], r["kind"], f"{int(r['missing_count']):,}", f"{r['missing_pct']:.2f}%", f"{int(r['n_unique']):,}"] for _, r in mtop.iterrows()]
        E.append(_styled_table(["Feature", "Type", "Missing Rows", "Missing %", "Unique"], mrows, [2.7 * inch, 1.0 * inch, 1.2 * inch, 1.0 * inch, 1.1 * inch], st))
        E.append(Spacer(1, 5))

    # =========================================================================
    # PART B.1: LEAKAGE AUDIT
    # =========================================================================
    E += _part_header("PART B.1: Data Leakage Audit (Oversampling Before Split vs. Honest Splits)", st)
    E.append(
        Paragraph(
            _clean_text(
                "To quantify the exact distortion caused by random oversampling before train/test splitting (the methodological "
                "error documented in our UCI credit-risk audit), we evaluate both a broad 10-classifier 75/25 study and a controlled "
                f"{len(cfg.seeds)}-split duplicate-safe 60/20/20 benchmark comparing global leaky ROS, train-only honest ROS, and "
                "untouched real baselines."
            ),
            st["body"],
        )
    )
    if len(broad_df):
        brows = [
            [
                r["model"],
                _fmt(r["leaky_ap"]),
                _fmt(r["leaky_f1_05"]),
                _fmt(r["honest_ros_ap"]),
                _fmt(r["honest_ros_f1_05"]),
                _fmt(r["honest_real_ap"]),
                f"+{_fmt(r['f1_inflation_vs_honest_ros'], 3)}" if r["f1_inflation_vs_honest_ros"] >= 0 else _fmt(r["f1_inflation_vs_honest_ros"], 3),
            ]
            for _, r in broad_df.sort_values("f1_inflation_vs_honest_ros", ascending=False).iterrows()
        ]
        E.append(
            _styled_table(
                ["Classifier", "Leaky AP", "Leaky F1", "Honest ROS AP", "Honest ROS F1", "Honest Real AP", "F1 Inflation"],
                brows,
                [1.8 * inch, 0.82 * inch, 0.82 * inch, 0.92 * inch, 0.92 * inch, 0.92 * inch, 0.80 * inch],
                st,
            )
        )
        E.append(Spacer(1, 6))
    E += _embed_figure(fig_dir / "fig03_leakage_audit.png", "Figure B1. Round-1 10-classifier F1 inflation under leaky global ROS (left) and controlled multi-split duplicate-safe audit (right).", st)

    # =========================================================================
    # PART B.2: LEAK-FREE THRESHOLD CALIBRATION
    # =========================================================================
    E += _part_header("PART B.2: Leak-Free vs. Leaky Discriminant Threshold Curves", st)
    E.append(
        Paragraph(
            _clean_text(
                "Cross-validating after applying SMOTE/SMOTE-NC creates synthetic near-duplicates across folds, artificially elevating "
                "F1 and keeping precision artificially near 1.0 across high thresholds. Below we contrast honest k-fold CV on real data, "
                "honest SMOTE/SMOTE-NC applied strictly inside each training fold, and the leaky SMOTE-before-CV diagnostic, alongside "
                "the exact flagged queue rate so extreme-threshold precision artifacts are transparent."
            ),
            st["body"],
        )
    )
    if len(thr_df):
        trows = [
            [
                r["regime"],
                r["model"],
                _fmt(r["opt_t"], 2),
                _fmt(r["opt_f1"]),
                _fmt(r["opt_prec"]),
                _fmt(r["opt_rec"]),
                _fmt(r["f1_at_05"]),
                _fmt(r["prec_cond_at_90"], 3),
                f"{r['queue_at_90']*100:.2f}%",
            ]
            for _, r in thr_df.iterrows()
        ]
        E.append(
            _styled_table(
                ["Evaluation Regime", "Model", "Opt t", "Opt F1", "Opt Prec", "Opt Rec", "F1@0.50", "Prec@0.90", "Queue@0.90"],
                trows,
                [1.65 * inch, 0.72 * inch, 0.49 * inch, 0.65 * inch, 0.68 * inch, 0.65 * inch, 0.65 * inch, 0.72 * inch, 0.79 * inch],
                st,
            )
        )
        E.append(Spacer(1, 6))
    E += _embed_figure(fig_dir / "fig04_threshold_curves.png", "Figure B2. Precision, Recall, F1, and Flagged Queue Rate across thresholds t in [0, 0.99] under honest vs. leaky CV.", st)

    # =========================================================================
    # PART B.3: EXPLAINABILITY
    # =========================================================================
    E += _part_header("PART B.3: Feature Explainability (Exact TreeSHAP & Permutation Importance)", st)
    E.append(
        Paragraph(
            _clean_text(
                "Out-of-sample predictor attributions are computed on the untouched split-101 test set using LightGBM exact TreeSHAP "
                "(pred_contrib=True, preserving native categorical columns without one-hot fragmentation) and multi-repeat "
                "permutation Average Precision drop."
            ),
            st["body"],
        )
    )
    if len(shap_df) and len(perm_df):
        top_n = min(10, len(shap_df), len(perm_df))
        erows = []
        for i in range(top_n):
            sr = shap_df.iloc[i]
            pr = perm_df.iloc[i]
            erows.append(
                [
                    str(i + 1),
                    sr["feature"],
                    _fmt(sr["mean_abs_shap"], 4),
                    pr["feature"],
                    f"{_fmt(pr['ap_drop_mean'], 4)} +/- {_fmt(pr['ap_drop_std'], 4)}",
                ]
            )
        E.append(
            _styled_table(
                ["Rank", "Top TreeSHAP Feature", "Mean |SHAP|", "Top Permutation Feature", "Test AP Drop (+/- SD)"],
                erows,
                [0.45 * inch, 2.0 * inch, 1.0 * inch, 2.0 * inch, 1.55 * inch],
                st,
                left_cols=(1, 3),
            )
        )
        E.append(Spacer(1, 6))
    E += _embed_figure(fig_dir / "fig05_explainability.png", "Figure B3. Top-15 predictors by LightGBM exact TreeSHAP (left) and untouched-test permutation AP drop (right).", st)

    # =========================================================================
    # PART B.4: SYNTHETIC GENERATOR FIDELITY & DOWNSTREAM UTILITY
    # =========================================================================
    E += _part_header("PART B.4: Synthetic Generator Fidelity & Downstream Utility Benchmark", st)
    E.append(
        Paragraph(
            _clean_text(
                "Every synthetic generator is fit strictly on training-split minority records (or training-split all-rows with pure "
                "positive-class rejection sampling for CTGAN, eliminating forced-label corruption) and audited on a 6-metric fidelity "
                "suite plus downstream utility across 4 classical classifiers over all duplicate-safe splits."
            ),
            st["body"],
        )
    )
    if len(fid_df):
        mfid = fid_df[~fid_df["kind"].isin(["ctgan_size_uncond", "ctgan_size_prior"])].sort_values("median_ks_num")
        frows = [
            [
                r["variant"],
                _fmt(r["median_ks_num"], 3),
                _fmt(r["max_ks_num"], 3),
                _fmt(r["median_tvd_cat"], 3),
                f"{r['boundary_clamp_pct']*100:.2f}%" if pd.notna(r["boundary_clamp_pct"]) else "N/A",
                _fmt(r["corr_frob_err"], 2),
                _fmt(r["c2st_auc"], 3),
            ]
            for _, r in mfid.iterrows()
        ]
        E.append(
            _styled_table(
                ["Generator Variant", "Med KS", "Max KS", "Med Cat TVD", "Clamp %", "Corr Frob", "C2ST AUC"],
                frows,
                [2.2 * inch, 0.72 * inch, 0.72 * inch, 0.88 * inch, 0.82 * inch, 0.82 * inch, 0.84 * inch],
                st,
            )
        )
        E.append(Spacer(1, 6))
    E += _embed_figure(fig_dir / "fig06_generator_fidelity.png", "Figure B4. Synthetic minority-class statistical fidelity across marginal KS, boundary clamping, joint correlation error, and 5-fold C2ST distinguishability.", st)

    if len(down_df):
        mdown = down_df[~down_df["kind"].isin(["ctgan_size_uncond", "ctgan_size_prior"])].merge(
            pair_df[["variant", "delta_ap_mean", "delta_ap_std"]], on="variant", how="left"
        )
        drows = [
            [
                r["variant"],
                f"{int(round(r['added_rows'])):,}",
                f"{_fmt(r['ap_mean'])} +/- {_fmt(r['ap_std'], 3)}",
                _fmt(r["delta_ap_mean"]),
                _fmt(r["roc_auc_mean"]),
                _fmt(r["f1_val_mean"]),
                _fmt(r["f1_05_mean"]),
            ]
            for _, r in mdown.iterrows()
        ]
        E.append(Paragraph("Downstream 4-Classifier Summary (Untouched Test Splits)", st["h2"]))
        E.append(
            _styled_table(
                ["Variant", "Added Rows", "Test AP (+/- SD)", "Paired dAP", "ROC-AUC", "F1 (Val t)", "F1 (t=0.5)"],
                drows,
                [2.05 * inch, 0.82 * inch, 1.25 * inch, 0.72 * inch, 0.72 * inch, 0.72 * inch, 0.72 * inch],
                st,
            )
        )
        E.append(Spacer(1, 6))

    if len(piv_df):
        main_piv = piv_df[~piv_df["variant"].str.startswith("ctgan_size_")]
        cols = [c for c in ["logistic_regression", "hist_gradient_boosting", "random_forest", "extra_trees"] if c in main_piv.columns]
        if cols:
            prows = [[r["variant"]] + [_fmt(r[c]) for c in cols] for _, r in main_piv.iterrows()]
            E.append(Paragraph("Mean Test Average Precision Broken Down by Classifier", st["h2"]))
            cw = [2.4 * inch] + [(4.6 / len(cols)) * inch] * len(cols)
            E.append(_styled_table(["Variant"] + [c.replace("_", " ").title() for c in cols], prows, cw, st))
            E.append(Spacer(1, 6))

    E += _embed_figure(fig_dir / "fig07_downstream_benchmark.png", "Figure B5. Downstream 4-classifier test AP (left) and paired delta AP relative to the untouched real baseline (right).", st)

    # =========================================================================
    # PART B.5: CONTROLLED CTGAN SIZE SCALING
    # =========================================================================
    sz_df = down_df[down_df["kind"].isin(["ctgan_size_uncond", "ctgan_size_prior"])].sort_values(["kind", "added_rows"]) if len(down_df) else pd.DataFrame()
    if len(sz_df):
        E += _part_header("PART B.5: Controlled CTGAN Volume-Scaling Diagnostic (Drift vs. Prior Shift)", st)
        E.append(
            Paragraph(
                _clean_text(
                    "Adding massive volumes of CTGAN samples degrades downstream ranking performance. To isolate whether degradation "
                    "stems from class-prior shift or cumulative synthetic feature-distribution drift, we compare Unconditional CTGAN "
                    "expansion against Prior-Matched CTGAN expansion (preserving exact real training prevalence) across growing synthetic volumes."
                ),
                st["body"],
            )
        )
        srows = [
            [
                r["variant"],
                f"{int(round(r['added_rows'])):,}",
                f"{r['train_pos_share']*100:.2f}%",
                _fmt(r["ap_mean"]),
                _fmt(r["roc_auc_mean"]),
                _fmt(r["f1_val_mean"]),
                _fmt(r["f1_05_mean"]),
            ]
            for _, r in sz_df.iterrows()
        ]
        E.append(
            _styled_table(
                ["Scaling Variant", "Added Rows", "Train Pos %", "Test AP", "ROC-AUC", "F1 (Val t)", "F1 (t=0.5)"],
                srows,
                [2.1 * inch, 0.85 * inch, 0.85 * inch, 0.80 * inch, 0.80 * inch, 0.80 * inch, 0.80 * inch],
                st,
            )
        )
        E.append(Spacer(1, 6))
        E += _embed_figure(fig_dir / "fig08_ctgan_size_scaling.png", "Figure B6. Unconditional vs. prior-matched CTGAN volume scaling showing that ranking loss is driven by feature drift.", st)

    # =========================================================================
    # PART B.6: NEURAL CLASSIFIERS & HYPERPARAMETER TUNING
    # =========================================================================
    if len(neu_df) or len(tune_df):
        E += _part_header("PART B.6: Neural Classifiers (PyTorch MLP & Tabular Transformer)", st)
        E.append(
            Paragraph(
                _clean_text(
                    "To verify whether conclusions generalize beyond tree ensembles and linear models, we train a 2-layer Tabular MLP "
                    "(128-64, LayerNorm, Dropout 0.2) and a Feature-Token Transformer (AdamW, unweighted BCE, early stopping on validation AP) "
                    "on untouched real data and the primary synthetic tables."
                ),
                st["body"],
            )
        )
        if len(neu_df):
            nrows = [
                [
                    r["variant"],
                    r["model"],
                    f"{_fmt(r['average_precision_mean'])} +/- {_fmt(r['average_precision_std'], 3)}",
                    _fmt(r["roc_auc_mean"]),
                    _fmt(r["f1_val_cutoff_mean"]),
                    _fmt(r["f1_05_mean"]),
                ]
                for _, r in neu_df.iterrows()
            ]
            E.append(
                _styled_table(
                    ["Training Source", "Neural Model", "Test AP (+/- SD)", "ROC-AUC", "F1 (Val t)", "F1 (t=0.5)"],
                    nrows,
                    [2.05 * inch, 1.35 * inch, 1.25 * inch, 0.78 * inch, 0.78 * inch, 0.79 * inch],
                    st,
                    left_cols=(0, 1),
                )
            )
            E.append(Spacer(1, 6))
        if len(tune_df):
            E.append(Paragraph("Split-101 Learning-Rate x Batch-Size Tuning Grid (Untouched Real Split)", st["h2"]))
            trows = [
                [
                    r["model"],
                    f"{r['lr']:.0e}",
                    str(int(r["batch_size"])),
                    str(int(r["best_epoch"])),
                    _fmt(r["best_val_ap"]),
                    _fmt(r["average_precision"]),
                    _fmt(r["f1_val_cutoff"]),
                ]
                for _, r in tune_df.sort_values(["model", "best_val_ap"], ascending=[True, False]).iterrows()
            ]
            E.append(
                _styled_table(
                    ["Neural Model", "LR", "Batch", "Best Ep", "Val AP", "Test AP", "Test F1"],
                    trows,
                    [1.7 * inch, 0.8 * inch, 0.75 * inch, 0.75 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch],
                    st,
                )
            )
            E.append(Spacer(1, 6))

    # =========================================================================
    # PART B.7: CLASS-BALANCE CONTROLS
    # =========================================================================
    if len(bal_df):
        E += _part_header("PART B.7: Classical Class-Balance Controls", st)
        E.append(
            Paragraph(
                _clean_text(
                    "Across all duplicate-safe splits, we benchmark zero-synthesis class_weight='balanced', train-only Random "
                    "Oversampling (ROS), and train-only SMOTE/SMOTE-NC against the unweighted real baseline."
                ),
                st["body"],
            )
        )
        crows = [
            [
                r["control"],
                f"{_fmt(r['average_precision_mean'])} +/- {_fmt(r['average_precision_std'], 3)}",
                _fmt(r["roc_auc_mean"]),
                _fmt(r["f1_val_cutoff_mean"]),
                _fmt(r["f1_05_mean"]),
                _fmt(r["recall_05_mean"]),
                _fmt(r["precision_05_mean"]),
            ]
            for _, r in bal_df.sort_values("average_precision_mean", ascending=False).iterrows()
        ]
        E.append(
            _styled_table(
                ["Balance Control", "Test AP (+/- SD)", "ROC-AUC", "F1 (Val t)", "F1 (t=0.5)", "Rec@0.5", "Prec@0.5"],
                crows,
                [1.8 * inch, 1.25 * inch, 0.78 * inch, 0.78 * inch, 0.78 * inch, 0.80 * inch, 0.81 * inch],
                st,
            )
        )
        E.append(Spacer(1, 6))
        E += _embed_figure(fig_dir / "fig09_balance_controls.png", "Figure B7. Classical class-balance controls across all four primary classifiers.", st)

    # =========================================================================
    # PART C: COMPLETE PARAMETER REGISTRY, PROVENANCE & LIMITATIONS
    # =========================================================================
    E += _part_header("PART C: Parameter Registry, Reproducibility & Methodological Limitations", st)
    hw = prof.get("hardware", {})
    reg_rows = [
        ["Split Protocol & Seeds", f"Duplicate-safe StratifiedGroupKFold 60/20/20; seeds={list(cfg.seeds)}"],
        ["Threshold CV Protocol", f"{cfg.cv_folds}-fold StratifiedKFold; grid t in [0.00, 0.99] step 0.01"],
        ["Classical Classifiers", f"LogReg (lbfgs, 1000 iter), HistGB (iter={cfg.hgb_max_iter}), RF & ET (n={cfg.rf_estimators}, min_leaf=3)"],
        ["TabDDPM-MLP & Transformer", f"MLP epochs={cfg.diff_mlp_epochs}, Trf epochs={cfg.diff_trf_epochs}, T={cfg.diff_steps}, bs={cfg.diff_batch_size}, cosine beta"],
        ["CTGAN & TVAE", f"CTGAN def={cfg.ctgan_def_epochs} ep, all-rows={cfg.ctgan_all_epochs} ep (max_fit={cfg.ctgan_all_max_fit_rows:,}), TVAE={cfg.tvae_epochs} ep"],
        ["CTGAN Size-Scaling Grid", f"Added rows={list(cfg.ctgan_size_grid)} on seeds={list(cfg.size_seeds)} (unconditional vs. prior-matched)"],
        ["Neural Classifiers", f"MLP(128-64) & TabularTransformer; epochs={cfg.neural_epochs}, patience={cfg.neural_patience}, bs={cfg.neural_batch_size}"],
        ["Explainability", f"LightGBM exact TreeSHAP (<=3,000 test rows) + Permutation AP drop ({cfg.perm_repeats} repeats)"],
        ["Hardware Provenance", f"{hw.get('platform', 'N/A')} | device={hw.get('device_str', 'N/A')} | Python {hw.get('python', '')} | PyTorch {hw.get('torch', '')}"],
    ]
    E.append(_styled_table(["Component", "Exact Configuration / Provenance"], reg_rows, [2.2 * inch, 4.8 * inch], st, left_cols=(0, 1)))
    E.append(Spacer(1, 6))

    E.append(Paragraph("Exact Command to Reproduce This Report", st["h2"]))
    E.append(
        Paragraph(
            _clean_text(f"python3 run_all.py --mode {cfg.mode} --datasets {dataset_key}"),
            st["code"],
        )
    )
    E.append(Paragraph("Methodological Limitations & Practitioner Guidance", st["h2"]))
    for b in [
        "Synthetic tabular oversampling shifts class priors and introduces feature-manifold approximation error; threshold calibration on untouched real data should always be the primary operating baseline before deploying synthetic augmentation.",
        "Extreme class imbalance (e.g., 0.17% fraud) limits minority-class sample counts available to generative models; capped synthetic expansion avoids memory blowup while remaining sensitive to mode collapse.",
        "Customer-level temporal aggregation (such as latest statement snapshot + statement_count for AMEX) prevents multi-statement customer leakage across splits, though richer lag/trend aggregations can further raise absolute AP in production.",
    ]:
        E.append(Paragraph(_clean_text(f"* {b}"), st["bullet"]))

    # Build once cleanly (never reuse E)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pdf = pdf_path.with_suffix(".pdf.tmp")

    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(C_MUTED)
        canvas.drawString(0.75 * inch, 0.45 * inch, _clean_text(f"{spec.title} - Leak-Free Credit/Fraud Benchmark ({cfg.mode})"))
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(tmp_pdf),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.70 * inch,
        title=_clean_text(f"{spec.title} Publication Report"),
    )
    doc.build(E, onFirstPage=_footer, onLaterPages=_footer)
    tmp_pdf.replace(pdf_path)


def compile_cross_dataset_summary(reports_dir: Path, results_dir: Path, dataset_keys: list[str]) -> Path:
    """Writes a single Cross_Dataset_Summary.csv comparing headline metrics across all completed datasets."""
    rows = []
    for key in dataset_keys:
        ds_dir = results_dir / key
        prof_p = ds_dir / "eda/profile.json"
        if not prof_p.exists():
            continue
        prof = json.loads(prof_p.read_text())
        broad = _read_csv_safe(ds_dir / "leak_audit/broad_10model_leak.csv")
        down = _read_csv_safe(ds_dir / "generators/downstream_summary.csv")
        fid = _read_csv_safe(ds_dir / "generators/fidelity_summary.csv")
        neu = _read_csv_safe(ds_dir / "neural/neural_summary.csv")

        real_ap = float(down.loc[down["variant"] == "real", "ap_mean"].iloc[0]) if len(down) and (down["variant"] == "real").any() else np.nan
        real_auc = float(down.loc[down["variant"] == "real", "roc_auc_mean"].iloc[0]) if len(down) and (down["variant"] == "real").any() else np.nan
        real_f1 = float(down.loc[down["variant"] == "real", "f1_val_mean"].iloc[0]) if len(down) and (down["variant"] == "real").any() else np.nan

        non_real = down[~down["kind"].isin(["baseline", "ctgan_size_uncond", "ctgan_size_prior"])] if len(down) else pd.DataFrame()
        best_gen = str(non_real.iloc[0]["variant"]) if len(non_real) else ""
        best_gen_ap = float(non_real.iloc[0]["ap_mean"]) if len(non_real) else np.nan

        mfid = fid[~fid["kind"].isin(["ctgan_size_uncond", "ctgan_size_prior"])] if len(fid) else pd.DataFrame()
        best_fid = str(mfid.iloc[0]["variant"]) if len(mfid) else ""
        best_ks = float(mfid.iloc[0]["median_ks_num"]) if len(mfid) else np.nan

        best_neu_ap = float(neu["average_precision_mean"].max()) if len(neu) else np.nan

        rows.append(
            dict(
                dataset_key=key,
                title=DATASET_SPECS[key].title,
                pdf_file=DATASET_SPECS[key].pdf_filename,
                rows_used=prof.get("rows_used"),
                n_features=prof.get("n_features"),
                positive_rate_pct=round(prof.get("positive_rate", 0.0) * 100, 3),
                max_leak_f1_inflation=round(float(broad["f1_inflation_vs_honest_ros"].max()), 4) if len(broad) else np.nan,
                real_mean_ap=round(real_ap, 4) if pd.notna(real_ap) else np.nan,
                real_mean_roc_auc=round(real_auc, 4) if pd.notna(real_auc) else np.nan,
                real_mean_f1_val=round(real_f1, 4) if pd.notna(real_f1) else np.nan,
                best_generator_variant=best_gen,
                best_generator_ap=round(best_gen_ap, 4) if pd.notna(best_gen_ap) else np.nan,
                best_generator_delta_ap=round(best_gen_ap - real_ap, 4) if pd.notna(best_gen_ap) and pd.notna(real_ap) else np.nan,
                best_fidelity_variant=best_fid,
                best_fidelity_median_ks=round(best_ks, 4) if pd.notna(best_ks) else np.nan,
                best_neural_ap=round(best_neu_ap, 4) if pd.notna(best_neu_ap) else np.nan,
            )
        )
    out = reports_dir / "Cross_Dataset_Summary.csv"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out
