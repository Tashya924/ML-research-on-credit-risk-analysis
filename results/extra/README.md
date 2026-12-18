# Extra experiments: leak audit and balance control

Scripts: `scripts/leak_audit.py`, `scripts/balance_control.py` (run from the repo root; CPU only, 4 threads). Seeds 101, 202, 303, 404, 505. Classifiers from `creditrisk/classifiers.py` (logistic regression, hist gradient boosting, random forest, extra trees), unchanged parameters. Metrics from `creditrisk/metrics.py`. F1 cutoff: the repo's 0.05-0.95 grid, chosen on the validation partition only; no test-set choice of anything. All values are mean (sample SD, ddof=1) over 5 seeds. Runtime: A 54 s, B 82 s. Tests: `tests/test_extra_scripts.py`.

## A. Leak audit

- LEAKY: fit the repo preprocessor (scaler plus one-hot) on all 30,000 rows, RandomOverSampler (50/50) on all rows, then stratified random 60/20/20 split. Duplicate rows, and oversampled copies, land in train, validation and test. The test set is also 50/50.
- HONEST: the repo split (`partitions`, duplicate feature groups together), preprocessor fitted on train, RandomOverSampler (50/50) on training rows only; the test set is the real ~22% default-rate partition.

| model | pipeline | AP | ROC-AUC | F1 | precision | recall |
|---|---|---|---|---|---|---|
| extra_trees | honest | 0.536 (0.011) | 0.765 (0.005) | 0.527 (0.010) | 0.523 (0.029) | 0.534 (0.037) |
| extra_trees | leaky | 0.860 (0.005) | 0.864 (0.005) | 0.795 (0.007) | 0.745 (0.020) | 0.853 (0.030) |
| hist_gradient_boosting | honest | 0.548 (0.012) | 0.779 (0.006) | 0.542 (0.014) | 0.527 (0.027) | 0.561 (0.036) |
| hist_gradient_boosting | leaky | 0.823 (0.005) | 0.828 (0.003) | 0.762 (0.003) | 0.682 (0.017) | 0.864 (0.023) |
| logistic_regression | honest | 0.537 (0.010) | 0.767 (0.005) | 0.533 (0.011) | 0.526 (0.016) | 0.542 (0.030) |
| logistic_regression | leaky | 0.785 (0.005) | 0.774 (0.004) | 0.710 (0.004) | 0.608 (0.024) | 0.857 (0.042) |
| random_forest | honest | 0.547 (0.009) | 0.776 (0.005) | 0.538 (0.009) | 0.519 (0.008) | 0.558 (0.015) |
| random_forest | leaky | 0.922 (0.005) | 0.929 (0.004) | 0.871 (0.005) | 0.835 (0.012) | 0.910 (0.014) |

Leaky minus honest:

| model | AP gap | ROC-AUC gap | F1 gap | precision gap | recall gap |
|---|---|---|---|---|---|
| extra_trees | +0.324 | +0.099 | +0.268 | +0.223 | +0.319 |
| hist_gradient_boosting | +0.275 | +0.050 | +0.220 | +0.155 | +0.303 |
| logistic_regression | +0.248 | +0.007 | +0.177 | +0.083 | +0.315 |
| random_forest | +0.375 | +0.153 | +0.333 | +0.315 | +0.352 |

Caveat: the leaky test set has a 50% default rate versus about 22% honest, so AP, precision and F1 are not on the same base rate. Part of the gap, notably for logistic regression (ROC-AUC gap only +0.007, which does not depend on prevalence), is prevalence and not memorisation. ROC-AUC gaps (+0.05 to +0.15 for trees) are the cleaner leakage signal. Honest numbers here are identical to the `ros` rows in B.

## B. Balance versus synthetic-quality control

Test AP / F1 (validation-F1 cutoff), means over 5 seeds. Columns: LR, HGB, RF, ET. `baseline` is this script's real-only run, which reproduces the repo `real` rows to 1e-16. `class_weight` uses `class_weight='balanced'` with no added rows (all four classifiers support it). `smotenc` standardises numeric columns on train, interpolates (k=5, imbalanced-learn 0.14.2), then undoes the scaling. Generator rows are copied from `results/credit_card/comparison_summary.csv`. SDs, ROC-AUC, precision and recall are in `balance_control_summary.csv` and `balance_control_vs_generators.csv`.

| variant | source | LR | HGB | RF | ET |
|---|---|---|---|---|---|
| baseline | this_script | 0.539 / 0.533 | 0.553 / 0.541 | 0.551 / 0.541 | 0.545 / 0.531 |
| class_weight | this_script | 0.537 / 0.533 | 0.554 / 0.541 | 0.550 / 0.538 | 0.544 / 0.531 |
| ros | this_script | 0.537 / 0.533 | 0.548 / 0.542 | 0.547 / 0.538 | 0.536 / 0.527 |
| smotenc | this_script | 0.529 / 0.524 | 0.527 / 0.514 | 0.528 / 0.521 | 0.520 / 0.511 |
| real | repo_comparison_summary | 0.539 / 0.533 | 0.553 / 0.541 | 0.551 / 0.541 | 0.545 / 0.531 |
| agss_interpolation | repo_comparison_summary | 0.536 / 0.531 | 0.510 / 0.507 | 0.522 / 0.518 | 0.534 / 0.523 |
| diffusion_mlp | repo_comparison_summary | 0.469 / 0.487 | 0.544 / 0.542 | 0.546 / 0.531 | 0.537 / 0.523 |
| diffusion_transformer | repo_comparison_summary | 0.522 / 0.521 | 0.528 / 0.522 | 0.534 / 0.519 | 0.529 / 0.518 |
| agss_diffusion_mlp | repo_comparison_summary | 0.430 / 0.463 | 0.539 / 0.538 | 0.544 / 0.531 | 0.533 / 0.520 |
| agss_diffusion_transformer | repo_comparison_summary | 0.525 / 0.523 | 0.527 / 0.524 | 0.532 / 0.520 | 0.532 / 0.517 |

## Interpretation

Under the honest protocol, balancing the training set did not help ranking or F1 for any of the four classifiers. Plain random oversampling and class weights are within about 0.01 AP of the real-only baseline (ROS up to 0.009 lower for extra trees), about one seed SD. SMOTE-NC is slightly worse (AP lower by about 0.01 to 0.025, F1 by about 0.01 to 0.03). The repo's synthetic generators land in the same range: AGSS interpolation and the diffusion variants are mostly at or below baseline, and no generator is clearly above the cheap controls. So there is no evidence here that synthetic row quality adds value beyond balance, and balance itself adds little once the cutoff is chosen on validation. Differences of a few thousandths are not distinguishable from noise with 5 overlapping splits, and the comparison is descriptive only. The leaky protocol inflates results strongly (F1 about 0.71 to 0.87 against 0.53 to 0.54 honest), most for random forest and extra trees, which can memorise the duplicated rows. Part of that gap reflects the different test base rate, as stated above. Any oversampling or augmentation result that fits preprocessing or resampling before the split should be treated as invalid.
