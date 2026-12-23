# Leak-Free Multi-Dataset Credit & Fraud Risk Benchmark (Apple M5 Pro 64 GB)

A self-contained, crash-resilient, checkpointed research codebase replicating our complete leak-free credit-risk methodology across **4 major Kaggle credit & fraud benchmarks**, producing **4 standalone publication-ready PDF reports** (one per dataset) plus a unified cross-dataset comparison table.

## Covered Datasets (4 Independent Publication PDFs)

| Dataset Key | Kaggle Source | Size & Prevalence | Output PDF |
| :--- | :--- | :--- | :--- |
| `give_me_some_credit` | [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) (`cs-training.csv`) | 150,000 rows, 10 numeric features, ~6.68% defaults, real missingness | `reports/GiveMeSomeCredit_Publication_Report.pdf` |
| `creditcard_fraud` | [ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`creditcard.csv`) | 284,807 rows, 30 numeric features, 0.172% fraud (578:1) | `reports/CreditCardFraud_Publication_Report.pdf` |
| `home_credit` | [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (`application_train.csv`) | 307,511 rows, 120 mixed features (104 num + 16 cat), ~8.07% defaults | `reports/HomeCredit_Publication_Report.pdf` |
| `amex_default` | [AMEX Default Prediction](https://www.kaggle.com/competitions/amex-default-prediction) (`train_data.csv` + `train_labels.csv`) | 5.53M monthly rows streamed to 458,913 customers, 188 mixed features, ~25.9% defaults | `reports/AmexDefault_Publication_Report.pdf` |

Cross-dataset headline table: `reports/Cross_Dataset_Summary.csv`.

---

## Complete 8-Stage Pipeline (Matches Our Verified UCI Publication Study)

Every dataset executes the exact same leak-free 8-stage pipeline:

1. **`eda`** — Schema audit, exact duplicate feature-vector check, missingness table, numeric summaries, and top-20 correlation matrix.
2. **`leak_audit`** — Round-1 broad 10-classifier leakage audit (global ROS before 75/25 split vs. train-only honest ROS & untouched real) + controlled 5-split duplicate-safe 60/20/20 `StratifiedGroupKFold` audit across 4 core classifiers.
3. **`threshold_cv`** — Leak-free 10-fold CV threshold calibration curves on real data and strictly in-fold SMOTE/SMOTE-NC vs. diagnostic reproduction of leaky SMOTE-before-CV, plus flagged queue rates and multi-split test curves.
4. **`explainability`** — Out-of-sample LightGBM exact TreeSHAP (`pred_contrib=True`, preserving native categoricals) + multi-repeat untouched-test permutation Average Precision drop.
5. **`balance_control`** — 5-split comparison of untouched Real baseline, `class_weight="balanced"`, train-only ROS, and train-only SMOTE (pure-numeric) / SMOTE-NC (mixed).
6. **`generators`** — Per-seed checkpointed benchmark of:
   - **AGSS Interpolation** (validation-selected DBSCAN density quantile + within-cluster mixed/numeric interpolation)
   - **Converged TabDDPM-MLP** (`ProbSpaceMLPDiffusion`, 600 epochs, cosine schedule, pure-numeric & mixed safe) + **AGSS + TabDDPM-MLP**
   - **TabDDPM-Transformer** (`FeatureTokenDenoiser`) + **AGSS + TabDDPM-Transformer**
   - **Fixed CTGAN** (Defaulters-Only Raw, Defaulters-Only QuantileTransformer-matched, and All-Rows Pure Rejection Sampling with zero forced-label corruption)
   - **TVAE** (Defaulters-Only)
   - **6-Metric Fidelity Audit** (Median/Max numeric KS, Median categorical TVD, Boundary-clamping %, Correlation Frobenius Error, 5-fold C2ST ROC-AUC)
   - **Controlled CTGAN Size-Scaling Diagnostic** (10k / 50k / 100k Unconditional vs. Prior-Matched to isolate feature drift from prior shift)
7. **`neural`** — Per-job checkpointed PyTorch **Tabular MLP** (`128-64`) and **Feature-Token Transformer** across untouched real data + key generated tables, plus split-101 `lr x batch_size` tuning grid.
8. **`report`** — Generates 9 publication-grade 260-DPI figures and compiles the standalone multi-page PDF report.

---

## Quick Start on Apple M5 Pro 64 GB

### Step 1: Unzip & Place Datasets
Unzip the folder and open Terminal inside `credit-risk-multidataset-benchmark/`.

**Option A — Automatic download via Kaggle CLI (recommended):**
1. Download your API token from `https://www.kaggle.com/settings` -> **Create New Token** and place it at `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`).
2. Click **"I Understand and Accept"** once on Kaggle for the 3 competitions:
   - https://www.kaggle.com/c/GiveMeSomeCredit/rules
   - https://www.kaggle.com/c/home-credit-default-risk/rules
   - https://www.kaggle.com/competitions/amex-default-prediction/rules
3. Run:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/download_kaggle_data.py
```

**Option B — Manual placement:**
Place the unzipped CSV (or Parquet) files into:
```
data/
├── give_me_some_credit/cs-training.csv
├── creditcard_fraud/creditcard.csv
├── home_credit/application_train.csv
└── amex_default/
    ├── train_data.csv
    └── train_labels.csv
```
*(AMEX's 16.4 GB `train_data.csv` is streamed in 250k-row chunks using <4 GB RAM and cached once to `data/amex_default/amex_customers.parquet` for instant reloads on all subsequent stages and resumes.)*

---

### Step 2: Launch the Unattended Overnight Run (Single Entry Point)

```bash
chmod +x run_overnight.sh
./run_overnight.sh
```

What `./run_overnight.sh` does automatically:
- Keeps your Mac awake all night (`caffeinate -dimsu`).
- Activates `.venv` and verifies all packages and Kaggle files.
- Runs `python3 run_all.py --mode full` with **subprocess isolation** per `(dataset, stage)` so 100% of RAM and Apple Silicon MPS unified memory is freed after every stage.
- **Checkpoints atomically** after every stage (`.done.json`), every seed (`seed_<sd>_metrics.csv`, `seed_<sd>_fidelity.csv`), and every neural training job (`neural_metrics.csv`).
- **Auto-retries up to 3 times** on any unexpected failure — and automatically falls back from `mps` to `cpu` on retry >= 2 if an Apple MPS kernel error ever occurs.
- Logs everything live to `logs/overnight_<timestamp>.log` and updates `results/run_status.json`.

### Resuming After Any Interruption
If your laptop restarts, loses power, or you press `Ctrl+C`, simply run the **exact same command again**:
```bash
./run_overnight.sh
```
All completed stages and per-seed checkpoints are skipped automatically, picking up exactly where it stopped.

### Useful CLI Overrides
```bash
# Run a faster 3-split sweep (~2.5-3.5 hours total on M5 Pro)
./run_overnight.sh --mode fast

# Run only specific datasets (e.g., Home Credit and AMEX)
./run_overnight.sh --datasets home_credit,amex_default

# Force re-generating only the 4 PDF reports from existing CSV checkpoints
python3 run_all.py --mode full --stages report --force

# Run a 2-minute synthetic smoke test (no Kaggle download needed)
python3 scripts/make_smoke_data.py --out /tmp/cb_smoke_data
python3 run_all.py --mode smoke --data-dir /tmp/cb_smoke_data --results-dir /tmp/cb_smoke_results --reports-dir /tmp/cb_smoke_reports
```

---

## Expected Overnight Runtime on Apple M5 Pro (64 GB Unified Memory)

| Dataset | Estimated Full 5-Split Time | Peak RAM |
| :--- | :---: | :---: |
| `give_me_some_credit` (150k rows, 10 cols) | ~45 - 65 min | ~3 GB |
| `creditcard_fraud` (285k rows, 30 cols) | ~60 - 90 min | ~5 GB |
| `home_credit` (308k rows, 120 mixed cols) | ~1.8 - 2.5 hrs | ~8 GB |
| `amex_default` (5.5M -> 459k customers, 188 mixed cols) | ~2.5 - 3.5 hrs (incl. ~8 min first-time CSV streaming) | ~12 GB |
| **Total Overnight Batch (all 4 PDFs)** | **~6 - 8.5 hours** | **<14 GB / 64 GB** |

---

## Project Layout

```
credit-risk-multidataset-benchmark/
├── run_overnight.sh              # Single-command macOS overnight launcher (caffeinate + auto-resume)
├── run_all.py                    # Crash-proof subprocess orchestrator with retries & MPS->CPU fallback
├── requirements.txt              # Verified Python dependencies
├── README.md                     # This guide
├── scripts/
│   ├── download_kaggle_data.py   # Kaggle API downloader & file checker
│   └── make_smoke_data.py        # Schema-exact miniature data generator for smoke verification
├── creditbench/
│   ├── config.py                 # 4 Kaggle DatasetSpecs & full/fast/smoke RunConfigs
│   ├── hardware.py               # Apple Silicon MPS/CPU detection, memory cleanup, atomic I/O
│   ├── datasets.py               # Schema loaders + streaming 16 GB AMEX customer aggregator
│   ├── preprocess.py             # Duplicate-safe StratifiedGroupKFold + training-only preprocessors
│   ├── metrics.py                # Validation threshold optimizer, metrics, 6-metric fidelity suite
│   ├── classifiers.py            # 4 core benchmark classifiers + 10-model broad leakage suite
│   ├── generators.py             # AGSS, Converged TabDDPM (MLP & Trf), Fixed CTGAN & TVAE
│   ├── neural.py                 # PyTorch TabularMLP & Feature-Token Transformer (MPS + CPU fallback)
│   ├── stages.py                 # All 8 checkpointed experimental stages
│   ├── figures.py                # 9 publication-grade 260-DPI matplotlib figures per dataset
│   └── report.py                 # Self-contained ReportLab PDF builder + cross-dataset summary CSV
└── vendor/tab_ddpm/              # Vendored TabDDPM Gaussian + Multinomial diffusion engine
```
