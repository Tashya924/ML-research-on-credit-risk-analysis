# Leak-Free Multi-Dataset Credit & Fraud Risk Benchmark (Apple M5 Pro 64 GB)

A **100% self-bootstrapping, zero-login, crash-resilient** research codebase replicating our complete leak-free credit-risk methodology across **4 major credit & fraud benchmarks**, producing **4 standalone publication-ready PDF reports** (one per dataset) plus a unified cross-dataset comparison table.

---

## True Zero-Preload / Zero-Login One-Command Run

Nothing needs to be pre-installed or logged in on the target Mac (no Kaggle login, no `kaggle.json`, no Homebrew, no `sudo`, no pre-downloaded CSVs):

```bash
unzip credit_risk_multidataset_m5pro.zip
cd credit-risk-multidataset-benchmark
chmod +x run_overnight.sh
./run_overnight.sh
```

What `./run_overnight.sh` automatically handles on a brand-new Mac:
1. **Python 3.12 Bootstrap:** Uses an existing Python 3.10-3.12 if present; if the Mac only has bare macOS without Python 3.10+, it automatically downloads standalone `uv` locally into `.bin/` (no `sudo`, no Homebrew) and provisions a local arm64 Python 3.12 `.venv`.
2. **Dependency Installation & Bare-Mac `libomp` Self-Healing:** Installs `requirements.txt` (with automatic network retries) and runs `scripts/bootstrap_macos_deps.py` to wire `scikit-learn`'s bundled `libomp.dylib` into `lightgbm` (with Apple Silicon `codesign`), so LightGBM works out-of-the-box without `brew install libomp`.
3. **Zero-Login Automatic Dataset Download (~1.7 GB total):** Downloads all 4 datasets automatically from verified unauthenticated HTTPS mirrors (Hugging Face Hub + OpenML fallbacks) with byte-level HTTP `Range` resume — **no Kaggle account or API token required** (if `~/.kaggle/kaggle.json` exists, Kaggle CLI is also available as an extra fallback).
4. **Unattended Overnight Execution:** Runs `caffeinate -dimsu python run_all.py --mode full` with subprocess memory isolation per `(dataset, stage)`, atomic step- and seed-level checkpointing, automatic retries, and automatic `mps -> cpu` fallback.

### Resuming After Any Interruption
If interrupted at any point (even mid-download or mid-seed), run the **exact same command** again:
```bash
./run_overnight.sh
```
Partial file downloads resume from the exact byte offset (`.part`), and completed stages/seeds are skipped automatically.

---

## Covered Datasets & Output PDFs

| Dataset Key | Source & Auto-Download Size | Rows & Prevalence | Output PDF |
| :--- | :--- | :--- | :--- |
| `give_me_some_credit` | Give Me Some Credit (`cs-training.csv`, ~5.4 MB zip) | 150,000 rows, 10 numeric features, ~6.68% defaults | `reports/GiveMeSomeCredit_Publication_Report.pdf` |
| `creditcard_fraud` | ULB Credit Card Fraud (`creditcard.csv`, ~144 MB) | 284,807 rows, 30 numeric features, 0.172% fraud (578:1) | `reports/CreditCardFraud_Publication_Report.pdf` |
| `home_credit` | Home Credit Default Risk (`application_train.csv`, ~158 MB) | 307,511 rows, 120 mixed features (104 num + 16 cat), ~8.07% defaults | `reports/HomeCredit_Publication_Report.pdf` |
| `amex_default` | AMEX Default Prediction (`labeled_train.parquet`, ~1.37 GB compressed Parquet -> cached `amex_customers.parquet`) | 5.53M monthly statements streamed to 458,913 unique customers, 188 mixed features, ~25.9% defaults | `reports/AmexDefault_Publication_Report.pdf` |

Cross-dataset headline table: `reports/Cross_Dataset_Summary.csv`.

---

## Complete 8-Stage Pipeline (Matches Our Verified UCI Publication Study)

Every dataset runs the exact same leak-free 8-stage study:
1. **`eda`** — Schema audit, exact duplicate feature-vector check, missingness table, numeric summaries, and top-20 correlation matrix.
2. **`leak_audit`** — Round-1 broad 10-classifier leakage audit (global ROS before 75/25 split vs. train-only honest ROS & untouched real) + controlled 5-split duplicate-safe 60/20/20 `StratifiedGroupKFold` audit across 4 core classifiers.
3. **`threshold_cv`** — Leak-free 10-fold CV threshold calibration curves on real data and strictly in-fold SMOTE/SMOTE-NC vs. diagnostic reproduction of leaky SMOTE-before-CV, plus flagged queue rates and multi-split test curves.
4. **`explainability`** — Out-of-sample LightGBM exact TreeSHAP (`pred_contrib=True`, preserving native categoricals) + multi-repeat untouched-test permutation Average Precision drop.
5. **`balance_control`** — 5-split comparison of untouched Real baseline, `class_weight="balanced"`, train-only ROS, and train-only SMOTE (pure-numeric) / SMOTE-NC (mixed).
6. **`generators`** — Per-seed checkpointed benchmark of AGSS Interpolation, Converged TabDDPM-MLP (`ProbSpaceMLPDiffusion`), AGSS + TabDDPM-MLP, TabDDPM-Transformer, AGSS + TabDDPM-Transformer, Fixed CTGAN (Defaulters Raw, Defaulters QuantileTransformer, All-Rows Pure Rejection Sampling with zero label corruption), TVAE, 6-metric statistical fidelity suite, and Controlled CTGAN Size Scaling (10k / 50k / 100k Unconditional vs. Prior-Matched).
7. **`neural`** — Per-job checkpointed PyTorch Tabular MLP (`128-64`) and Feature-Token Transformer across untouched real data + key generated tables, plus split-101 `lr x batch_size` tuning grid.
8. **`report`** — Generates 9 publication-grade 260-DPI figures and compiles the standalone multi-page PDF report.

---

## Useful CLI Overrides

```bash
# Faster 3-split sweep (~2.5-3.5 hours total on M5 Pro)
./run_overnight.sh --mode fast

# Run only specific datasets
./run_overnight.sh --datasets give_me_some_credit,creditcard_fraud

# Test dataset downloading & verification only
source .venv/bin/activate && python scripts/download_kaggle_data.py

# 2-minute offline synthetic smoke test (no internet download needed)
python3 scripts/make_smoke_data.py --out /tmp/cb_smoke_data
python3 run_all.py --mode smoke --no-auto-download --data-dir /tmp/cb_smoke_data --results-dir /tmp/cb_smoke_results --reports-dir /tmp/cb_smoke_reports
```

---

## Expected Overnight Runtime on Apple M5 Pro (64 GB Unified Memory)

| Step / Dataset | Estimated Time | Peak RAM |
| :--- | :---: | :---: |
| First-time auto-setup & 4-dataset download (~1.7 GB) | ~3 - 8 min (depends on Wi-Fi) | <1 GB |
| `give_me_some_credit` (150k rows, 10 cols) | ~45 - 65 min | ~3 GB |
| `creditcard_fraud` (285k rows, 30 cols) | ~60 - 90 min | ~5 GB |
| `home_credit` (308k rows, 120 mixed cols) | ~1.8 - 2.5 hrs | ~8 GB |
| `amex_default` (5.53M -> 459k customers, 188 mixed cols) | ~2.3 - 3.2 hrs (incl. ~2 min Parquet streaming) | ~12 GB |
| **Total Overnight Batch (all 4 PDFs)** | **~6 - 8.5 hours** | **<14 GB / 64 GB** |
