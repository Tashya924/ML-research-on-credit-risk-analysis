# Known issues

- **Stale conclusion in the historical AGSS notebook.** `credit_risk_agss_pipeline_result.ipynb` (commit 9beb41e, 19 Oct 2026, no longer in `main`) ends with a markdown conclusion saying AGSS lifts F1 to 0.5461. Its own executed output shows AGSS F1 0.47–0.49, below the corrected baseline (0.50–0.52). The final 5-split protocol agrees with the executed output: AGSS does not beat the original data. Do not cite that notebook's conclusion text.
- **Neural per-split results.** The 16 Nov 2026 Colab run (60 fits) is recorded only as the summary table in `results/neural/notebook_summary.md`. Per-split predictions, standard deviations and paired differences were written to the Colab user's Drive and are not in this repository.
- **Extra experiments.** `scripts/leak_audit.py` and `scripts/balance_control.py` need `imbalanced-learn` (now in `requirements.txt`). Outputs are in `results/extra/`.
