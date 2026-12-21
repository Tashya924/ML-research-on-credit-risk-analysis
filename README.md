# Credit-card synthetic data comparison

Use the existing `UCI_Credit_Card.csv`, generate training datasets with different methods, train prediction models, and compare their performance.

Read the [full publication-ready technical report (PDF)](docs/Credit_Risk_Research_Publication_Report.pdf), [audit resolutions and known issues](docs/KNOWN_ISSUES.md), [grounded report](docs/REPORT.md), [metric definitions](docs/METRICS.md), [worked evidence example](docs/EVIDENCE.md), and [full model comparison](docs/COMPARISON.md).

## December 2026 Forensic Audit & Corrected Benchmark

Following a full audit of earlier notebooks, threshold plots, and synthetic-data runs, [colab/Fixed_Credit_Risk_Experiments.ipynb](colab/Fixed_Credit_Risk_Experiments.ipynb) ([colab/fixed_experiments.py](colab/fixed_experiments.py)) was executed on Google Colab across all five duplicate-safe splits (`seeds 101–505`), with all CSV outputs archived under `results/fixed_experiments/`:

- **Leak-free threshold curves (`results/fixed_experiments/threshold_cv/`):** Replaces an earlier leaky SMOTE-before-CV curve (`F1 = 0.760–0.785`, `precision@0.95 = 1.000`) with honest 10-fold CV (`HistGB opt t = 0.29, F1 = 0.5465`) and in-fold SMOTE-NC (`opt t = 0.50, F1 = 0.5288`).
- **Unified Table 2 protocol test (`results/fixed_experiments/paper_protocol_v2/`):** Confirms protocol `P0` (no oversampling, Stratified 5-fold CV, column 5 scored as balanced accuracy) achieves 5-column MAE `0.0078` tuned (`0.0275` library defaults) — `6.8–11.7x` closer to Xu et al. (2024) Table 2 than oversampling protocols `P1–P3`.
- **Converged TabDDPM-MLP & fair CTGAN/TVAE benchmark (`results/fixed_experiments/generator_benchmark/`, `neural_fixed/`):** Fixes the 50-epoch boundary-clamping collapse in `diffusion_mlp` (`median KS 0.385 -> 0.025`, `C2ST AUC 1.000 -> 0.719`, 4-classifier AP `0.524 -> 0.5406`, `LogisticRegression` `+0.066` to `+0.107` AP recovery, neural MLP `0.5468` vs. real `0.5487`), fixes CTGAN rejection sampling (`AP 0.5144–0.5184` vs. `TVAE 0.5049`), and proves via prior-matched (`22.0%`) vs. unconditional size scaling that CTGAN's degradation with scale is driven by joint-distribution fidelity rather than class-prior shift.
- **Self-contained publication report:** Rebuild [docs/Credit_Risk_Research_Publication_Report.pdf](docs/Credit_Risk_Research_Publication_Report.pdf) anytime via `python scripts/build_publication_report.py`.

## Methods

- Original training data: baseline.
- AGSS interpolation guided by DBSCAN.
- Diffusion with an MLP denoiser.
- Diffusion with a feature-token Transformer denoiser.
- AGSS + DBSCAN-guided diffusion with MLP.
- AGSS + DBSCAN-guided diffusion with Transformer.

Prediction models: logistic regression, gradient boosting, random forest and extra trees. The Transformer is used in dataset generation. We chose Transformer from the requested Transformer-or-Mamba option.

Each generated training dataset retains the original training rows and adds generated defaults to balance the classes. `synthetic.csv.gz` contains the new rows; `training.csv.gz` contains the complete two-class training dataset. Validation and test records remain real.

## Run

Python 3.10+; run commands from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Short software check using a subset of the original CSV
python train.py --smoke --output results/my_check
python -m creditrisk.verify --input results/my_check

# Full comparison; use a fresh output directory
python train.py --output results/my_comparison
python -m creditrisk.verify --input results/my_comparison
python -m creditrisk.evidence --input results/my_comparison
python -m creditrisk.report --input results/my_comparison --output docs/REPORT.md
```

Defaults: five splits (101/202/303/404/505), diffusion checkpoints at 50/150 epochs, 100 timesteps, batch size 512 and four CPU threads per worker (two independent split workers by default). Checkpoints and F1 cutoffs are chosen on validation data. Test data never selects them. Completed jobs can be resumed with the same code/configuration and `--resume`.

## Delivered results

`results/credit_card/` contains only the requested comparison on the original dataset. The accepted grounded run regenerates the requested datasets and retrains the classifiers from scratch. It saves validation predictions for every candidate setting as well as final test predictions. `run.json` records the command, actual settings/versions, start/end times and frozen fitting source. Earlier reused-fit exports are archived and excluded.

- `metrics.csv`: every classifier, method, split and threshold.
- `comparison_summary.csv`: mean and standard deviation across splits.
- `paired_differences.csv`: changes from each classifier's original-data baseline.
- `dataset_inventory.csv`: paths to generated rows and complete training datasets.
- `seed_*/METHOD/`: datasets, fitted models, generator files and saved predictions.
- `verification.json`: model replay, independent metric, selection-score, loss-total and timing checks.
- `metric_evidence.csv`: every individual score's formula, substituted counts, prediction/model/data paths and hashes.
- `summary_evidence.csv`: the source evidence IDs behind each reported mean and sample SD.
- `selection_evidence.csv`: saved validation APs used for density/checkpoint selection.
- `metadata_evidence.csv`: the source and meaning of count, time and threshold fields.
- `evidence/`: readable real-row predictions, ranking contributions and complete validation cutoff grids.

The [method notes](docs/METHODS.md) describe the generation and evaluation settings. [Cleanup notes](docs/CLEANUP.md) explain the focused code changes.

## Colab deep learning

The [Colab notebook](colab/Credit_Risk_Deep_Learning.ipynb) and [instructions](colab/README.md) train MLP and Transformer default classifiers on the saved baseline and augmented datasets. The experiment ran on Colab on 16 Nov 2026 (commit 08996c7): 60 fits, two classifiers across six training sets and five saved splits. Its summary table is in [results/neural/notebook_summary.md](results/neural/notebook_summary.md). Mean AP on the real data is .5494 (MLP) and .5507 (Transformer). The best augmented set is AGSS+diffusion-MLP with the Transformer classifier at .5484. The original data score highest in both classifier columns. Per-split metrics, standard deviations and paired differences were not saved in this repository, so they are unavailable here. The [current code review](colab/REVIEW.md) separates the classical and neural results. Build the upload package from the current local files using `python -m colab.build_bundle`. Build the upload package from the current local files using `python -m colab.build_bundle`.

The Colab upload package is included at `colab/credit_risk_colab.zip`. It carries the current code and all 30 saved training inputs. The GitHub export also includes the accepted classical run's datasets, prediction arrays, evidence tables and generation checkpoints. Large fitted classical classifier files and historical local archives remain in the original workspace. Full classical model replay requires those fitted classifier files. Neural training has been run on Colab (see above); the neural prediction arrays, histories and weights remain on the Colab Drive output and are not in this repository.
