"""Experiment A: leaky (scale + oversample all rows, then random split) vs honest protocol.

Run from the repository root: python scripts/leak_audit.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from imblearn.over_sampling import RandomOverSampler  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from creditrisk.classifiers import MODEL_NAMES, make_models  # noqa: E402
from creditrisk.data import (  # noqa: E402
    CAT,
    TARGET,
    classifier_preprocessor,
    feature_groups,
    load_dataset,
    partitions,
)
from creditrisk.metrics import metrics, threshold  # noqa: E402

SEEDS = (101, 202, 303, 404, 505)
THREADS = 4
OUT = ROOT / "results" / "extra"
SCORES = ["average_precision", "roc_auc", "f1", "precision", "recall"]


def honest_split(frame, seed):
    """Repo split; training-only scaling and RandomOverSampler.

    Returns arrays plus row indices (into `frame`) of each partition, and the
    oversampled training row indices.
    """
    _, (tr, va, te) = partitions(frame, seed)
    x = frame.drop(columns=TARGET)
    pre = classifier_preprocessor(x, CAT).fit(x.iloc[tr])
    ros = RandomOverSampler(sampling_strategy=1.0, random_state=seed)
    ros.fit_resample(np.zeros((len(tr), 1)), frame[TARGET].to_numpy()[tr])
    tr_res = tr[ros.sample_indices_]
    return dict(
        train_rows=tr_res,
        validation_rows=va,
        test_rows=te,
        base_train=tr,
        xtr=pre.transform(x.iloc[tr_res]),
        ytr=frame[TARGET].to_numpy()[tr_res],
        xva=pre.transform(x.iloc[va]),
        yva=frame[TARGET].to_numpy()[va],
        xte=pre.transform(x.iloc[te]),
        yte=frame[TARGET].to_numpy()[te],
    )


def leaky_split(frame, seed):
    """Deliberately wrong: scale all rows, oversample all rows, then random ~60/20/20 split."""
    x = frame.drop(columns=TARGET)
    xa = classifier_preprocessor(x, CAT).fit_transform(x)
    y = frame[TARGET].to_numpy()
    xr, yr = RandomOverSampler(sampling_strategy=1.0, random_state=seed).fit_resample(xa, y)
    xd, xte, yd, yte = train_test_split(xr, yr, test_size=0.2, random_state=seed, stratify=yr)
    xtr, xva, ytr, yva = train_test_split(xd, yd, test_size=0.25, random_state=seed + 1, stratify=yd)
    return dict(xtr=xtr, ytr=ytr, xva=xva, yva=yva, xte=xte, yte=yte)


def evaluate(split, seed, pipeline):
    rows = []
    for name, model in make_models(seed, THREADS).items():
        model.fit(split["xtr"], split["ytr"])
        cutoff = threshold(split["yva"], model.predict_proba(split["xva"])[:, 1])  # validation only
        m = metrics(split["yte"], model.predict_proba(split["xte"])[:, 1], cutoff)
        rows.append(dict(pipeline=pipeline, seed=seed, model=name, threshold=cutoff,
                         train_rows=len(split["ytr"]), test_rows=len(split["yte"]),
                         test_default_rate=float(np.mean(split["yte"])), **{k: m[k] for k in SCORES}))
    return rows


def summarize(per_seed):
    agg = per_seed.groupby(["pipeline", "model"])[SCORES].agg(["mean", lambda s: s.std(ddof=1)])
    agg.columns = [f"{c}_{'mean' if s == 'mean' else 'sd'}" for c, s in agg.columns]
    agg = agg.reset_index()
    wide = agg.pivot(index="model", columns="pipeline")
    gap = pd.DataFrame({"model": wide.index})
    for c in SCORES:
        gap[f"{c}_leaky_minus_honest"] = (wide[(f"{c}_mean", "leaky")] - wide[(f"{c}_mean", "honest")]).to_numpy()
    return agg, gap.reset_index(drop=True)


def main():
    start = time.time()
    frame = load_dataset().frame
    rows = []
    with threadpool_limits(limits=THREADS):
        for seed in SEEDS:
            rows += evaluate(honest_split(frame, seed), seed, "honest")
            rows += evaluate(leaky_split(frame, seed), seed, "leaky")
            print(f"seed {seed} done {time.time() - start:.0f}s", flush=True)
    per_seed = pd.DataFrame(rows)
    summary, gap = summarize(per_seed)
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(OUT / "leak_audit_per_seed.csv", index=False)
    summary.to_csv(OUT / "leak_audit_summary.csv", index=False)
    gap.to_csv(OUT / "leak_audit_gap.csv", index=False)
    print(summary.round(4).to_string())
    print(gap.round(4).to_string())
    print(f"runtime_seconds={time.time() - start:.0f}")


if __name__ == "__main__":
    main()
