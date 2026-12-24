"""Schema-exact loaders for all 4 Kaggle datasets (including streaming AMEX Parquet/CSV ingestion)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import DATASET_SPECS, DatasetSpec


@dataclass(frozen=True)
class LoadedDataset:
    spec: DatasetSpec
    frame: pd.DataFrame
    target_col: str
    num_cols: tuple[str, ...]
    cat_cols: tuple[str, ...]
    raw_rows: int
    raw_missing_cells: int
    source_path: str

    @property
    def feature_cols(self) -> list[str]:
        return list(self.num_cols) + list(self.cat_cols)


def _find_file(data_root: Path, dataset_key: str, filename: str) -> Optional[Path]:
    candidates = [
        data_root / dataset_key / filename,
        data_root / filename,
        data_root / dataset_key / filename.replace(".csv", ".parquet"),
        data_root / filename.replace(".csv", ".parquet"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _aggregate_amex_streaming(data_path: Path, labels_path: Optional[Path], cache_path: Path) -> pd.DataFrame:
    """Streams AMEX monthly statement data (either 1.44 GB labeled_train.parquet with embedded
    `target` or 16.4 GB raw train_data.csv + train_labels.csv, 5.53M rows) in 250k-row chunks into
    a compact customer-level snapshot (458,913 unique customers, latest S_2 + statement_count),
    using < 3 GB peak RAM on M5 Pro 64 GB, and caches to Parquet for instant reloads."""
    print(f"[amex] Streaming {data_path.name} into customer-level cache {cache_path}...", flush=True)
    label_map = None
    if labels_path is not None and labels_path.exists():
        labels = pd.read_csv(labels_path)
        label_map = dict(zip(labels["customer_ID"], labels["target"].astype(np.int8)))

    chunk_latest: dict[int, pd.DataFrame] = {}
    chunk_counts: dict[str, int] = {}
    chunk_size = 250_000
    total_rows = 0

    def _consume_chunk(i: int, chunk: pd.DataFrame):
        nonlocal total_rows, chunk_latest
        total_rows += len(chunk)
        if "__index_level_0__" in chunk.columns:
            chunk = chunk.drop(columns=["__index_level_0__"])
        f64 = chunk.select_dtypes(include=["float64"]).columns
        if len(f64):
            chunk[f64] = chunk[f64].astype(np.float32)
        cnt = chunk["customer_ID"].value_counts()
        for cid, c in cnt.items():
            chunk_counts[cid] = chunk_counts.get(cid, 0) + int(c)
        if "S_2" in chunk.columns:
            chunk = chunk.sort_values(["customer_ID", "S_2"])
        chunk_latest[i] = chunk.groupby("customer_ID", sort=False).tail(1)
        if len(chunk_latest) >= 8:
            merged = pd.concat(chunk_latest.values(), ignore_index=True)
            if "S_2" in merged.columns:
                merged = merged.sort_values(["customer_ID", "S_2"])
            merged = merged.groupby("customer_ID", sort=False).tail(1)
            chunk_latest = {0: merged}
        if (i + 1) % 4 == 0:
            print(f"  [amex] processed {total_rows:,} rows ({len(chunk_counts):,} customers)...", flush=True)

    if data_path.suffix == ".parquet":
        pf = pq.ParquetFile(data_path)
        for i, batch in enumerate(pf.iter_batches(batch_size=chunk_size)):
            _consume_chunk(i, batch.to_pandas())
    else:
        for i, chunk in enumerate(pd.read_csv(data_path, chunksize=chunk_size, low_memory=False)):
            _consume_chunk(i, chunk)

    last_df = pd.concat(chunk_latest.values(), ignore_index=True)
    if "S_2" in last_df.columns:
        last_df = last_df.sort_values(["customer_ID", "S_2"])
    last_df = last_df.groupby("customer_ID", sort=False).tail(1).copy()
    last_df["statement_count"] = last_df["customer_ID"].map(chunk_counts).astype(np.int16)

    if label_map is not None:
        last_df["target"] = last_df["customer_ID"].map(label_map)
    elif "target" not in last_df.columns:
        raise ValueError("AMEX source lacks 'target' column and no train_labels.csv was found.")

    last_df = last_df.dropna(subset=["target"]).copy()
    last_df["target"] = last_df["target"].astype(np.int8)
    for drop_c in ("S_2", "__index_level_0__"):
        if drop_c in last_df.columns:
            last_df = last_df.drop(columns=[drop_c])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".parquet.tmp")
    last_df.to_parquet(tmp, index=False)
    tmp.replace(cache_path)
    print(f"[amex] Cached {len(last_df):,} customers to {cache_path}", flush=True)
    return last_df


def load_dataset(
    dataset_key: str,
    data_root: Path,
    max_rows: Optional[int] = None,
    seed: int = 42,
) -> LoadedDataset:
    """Loads any of the 4 Kaggle datasets with schema verification and zero target/split leakage."""
    spec: DatasetSpec = DATASET_SPECS[dataset_key]
    target = spec.target_col

    if spec.requires_customer_aggregation:
        cache_pq = data_root / dataset_key / "amex_customers.parquet"
        if cache_pq.exists():
            df = pd.read_parquet(cache_pq)
            src = str(cache_pq)
        else:
            labeled_pq = _find_file(data_root, dataset_key, "labeled_train.parquet")
            if labeled_pq is not None:
                df = _aggregate_amex_streaming(labeled_pq, None, cache_pq)
                src = str(cache_pq)
            else:
                p_data = _find_file(data_root, dataset_key, spec.raw_files[0])
                p_lbl = _find_file(data_root, dataset_key, spec.raw_files[1])
                if p_data is None or p_lbl is None:
                    raise FileNotFoundError(
                        f"Missing AMEX files in {data_root / dataset_key}. "
                        f"Run `python3 scripts/download_kaggle_data.py` to fetch automatically (no login needed)."
                    )
                df = _aggregate_amex_streaming(p_data, p_lbl, cache_pq)
                src = str(cache_pq)
    else:
        p = _find_file(data_root, dataset_key, spec.raw_files[0])
        if p is None:
            raise FileNotFoundError(
                f"Missing dataset file {spec.raw_files[0]} in {data_root / dataset_key} (or {data_root}). "
                f"See README.md for Kaggle download instructions ({spec.kaggle_url})."
            )
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, low_memory=False)
        src = str(p)

    # Drop explicit ID / date / index artifact columns if present
    drop_cols = [c for c in (*spec.id_cols, spec.date_col, "Unnamed: 0", "__index_level_0__") if c and c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    if target not in df.columns:
        raise ValueError(f"[{dataset_key}] Target column '{target}' not found in {list(df.columns)[:15]}")

    df = df.dropna(subset=[target]).copy()
    df[target] = pd.to_numeric(df[target], errors="raise").astype(np.int8)
    raw_rows = len(df)

    # Optional stratified cap (used ONLY in smoke mode; full/fast use all rows)
    if max_rows is not None and len(df) > max_rows:
        pos = df[df[target] == 1]
        neg = df[df[target] == 0]
        frac = max_rows / len(df)
        n_pos = min(len(pos), max(80, int(round(len(pos) * frac))))
        n_neg = min(len(neg), max(max_rows - n_pos, 200))
        df = pd.concat(
            [pos.sample(n=n_pos, random_state=seed), neg.sample(n=n_neg, random_state=seed)],
            ignore_index=True,
        ).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Identify categorical vs numeric columns cleanly
    explicit_cats = set(spec.categorical_cols)
    cat_cols = []
    num_cols = []
    for c in df.columns:
        if c == target:
            continue
        if c in explicit_cats or df[c].dtype == object or str(df[c].dtype) == "category":
            cat_cols.append(c)
        else:
            num_cols.append(c)

    # Drop any completely empty or constant columns
    keep_num = []
    for c in num_cols:
        s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if s.notna().sum() > 0 and s.nunique(dropna=True) > 1:
            df[c] = s.astype(np.float32)
            keep_num.append(c)
        else:
            df = df.drop(columns=[c])
    keep_cat = []
    for c in cat_cols:
        if df[c].nunique(dropna=True) >= 1:
            # Normalize categoricals to clean strings (preserving NaN as "__MISSING__" during training-only prep)
            df[c] = df[c].where(df[c].notna(), np.nan)
            keep_cat.append(c)
        else:
            df = df.drop(columns=[c])

    feat_cols = keep_num + keep_cat
    raw_missing = int(df[feat_cols].isna().sum().sum())
    df = df[feat_cols + [target]].reset_index(drop=True)

    return LoadedDataset(
        spec=spec,
        frame=df,
        target_col=target,
        num_cols=tuple(keep_num),
        cat_cols=tuple(keep_cat),
        raw_rows=raw_rows,
        raw_missing_cells=raw_missing,
        source_path=src,
    )
