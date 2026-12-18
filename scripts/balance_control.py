"""Experiment B: class balance vs synthetic-data quality control.

Variants (training rows only, real validation/test untouched):
  baseline      real training rows, no balancing
  ros           plain random oversampling to 50/50
  smotenc       SMOTE-NC to 50/50
  class_weight  class_weight='balanced', no extra rows
Run from the repository root: python scripts/balance_control.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from imblearn.over_sampling import SMOTENC, RandomOverSampler  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from creditrisk.classifiers import make_models  # noqa: E402
from creditrisk.data import CAT, TARGET, classifier_preprocessor, load_dataset, partitions  # noqa: E402
from creditrisk.metrics import metrics, threshold  # noqa: E402

SEEDS = (101, 202, 303, 404, 505)
THREADS = 4
OUT = ROOT / "results" / "extra"
REPO = ROOT / "results" / "credit_card"
SCORES = ["average_precision", "roc_auc", "f1", "precision", "recall"]
VARIANTS = ("baseline", "ros", "smotenc", "class_weight")


def balanced_training_rows(train, variant, seed):
    """Return the training frame for a variant; uses only `train` (never validation/test)."""
    x, y = train.drop(columns=TARGET), train[TARGET].to_numpy()
    if variant in ("baseline", "class_weight"):
        return x, y
    if variant == "ros":
        r = RandomOverSampler(sampling_strategy=1.0, random_state=seed)
        xr, yr = r.fit_resample(x, y)
        return xr.reset_index(drop=True), yr
    if variant == "smotenc":
        # Standardize numeric columns (train-only) so neighbour distances are not scale-dominated.
        num = [c for c in x if c not in CAT]
        scaler = StandardScaler().fit(x[num])
        z = x.copy()
        z[num] = scaler.transform(x[num])
        s = SMOTENC([list(z.columns).index(c) for c in CAT], sampling_strategy=1.0, random_state=seed)
        zr, yr = s.fit_resample(z, y)
        zr[num] = scaler.inverse_transform(zr[num])
        return zr.reset_index(drop=True), yr
    raise ValueError(variant)


def run_seed(frame, seed):
    (train, validation, test), _ = partitions(frame, seed)
    pre = classifier_preprocessor(train.drop(columns=TARGET), CAT).fit(train.drop(columns=TARGET))
    xva, yva = pre.transform(validation.drop(columns=TARGET)), validation[TARGET].to_numpy()
    xte, yte = pre.transform(test.drop(columns=TARGET)), test[TARGET].to_numpy()
    rows = []
    for variant in VARIANTS:
        xt, yt = balanced_training_rows(train, variant, seed)
        xt = pre.transform(xt)
        for name, model in make_models(seed, THREADS).items():
            if variant == "class_weight":
                model.set_params(class_weight="balanced")
            model.fit(xt, yt)
            cutoff = threshold(yva, model.predict_proba(xva)[:, 1])  # validation only
            m = metrics(yte, model.predict_proba(xte)[:, 1], cutoff)
            rows.append(dict(variant=variant, seed=seed, model=name, threshold=cutoff,
                             train_rows=len(yt), train_default_rate=float(np.mean(yt)),
                             **{k: m[k] for k in SCORES}))
    return rows


def summarize(per_seed):
    agg = per_seed.groupby(["variant", "model"], sort=False)[SCORES].agg(["mean", lambda s: s.std(ddof=1)])
    agg.columns = [f"{c}_{'mean' if s == 'mean' else 'sd'}" for c, s in agg.columns]
    return agg.reset_index()


def compare_with_repo(summary, per_seed):
    """Stack our variants with the repo's real/generator rows (validation_f1 policy)."""
    repo = pd.read_csv(REPO / "comparison_summary.csv")
    repo = repo[["method", "model"] + [f"{c}_{s}" for c in SCORES for s in ("mean", "sd")]]
    repo = repo.rename(columns={"method": "variant"})
    repo["source"] = "repo_comparison_summary"
    ours = summary.copy()
    ours["source"] = "this_script"
    out = pd.concat([ours, repo], ignore_index=True)
    base = out[out.variant == "baseline"].set_index("model")
    real = repo[repo.variant == "real"].set_index("model")
    for c in ("average_precision", "f1"):
        out[f"{c}_minus_baseline"] = out[f"{c}_mean"] - out.model.map(base[f"{c}_mean"])
    # sanity: our baseline should reproduce the repo's real rows
    chk = (base["f1_mean"] - real["f1_mean"]).abs().max(), (base["average_precision_mean"] - real["average_precision_mean"]).abs().max()
    print("baseline vs repo real, max abs diff (F1, AP):", chk)
    return out


def main():
    start = time.time()
    frame = load_dataset().frame
    rows = []
    with threadpool_limits(limits=THREADS):
        for seed in SEEDS:
            rows += run_seed(frame, seed)
            print(f"seed {seed} done {time.time() - start:.0f}s", flush=True)
    per_seed = pd.DataFrame(rows)
    summary = summarize(per_seed)
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(OUT / "balance_control_per_seed.csv", index=False)
    summary.to_csv(OUT / "balance_control_summary.csv", index=False)
    comparison = compare_with_repo(summary, per_seed)
    comparison.to_csv(OUT / "balance_control_vs_generators.csv", index=False)
    print(summary.round(4).to_string())
    print(f"runtime_seconds={time.time() - start:.0f}")


if __name__ == "__main__":
    main()
