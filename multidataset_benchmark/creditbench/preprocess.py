"""Duplicate-safe 60/20/20 splits and strictly training-only preprocessing & generator schemas."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler


def feature_groups(frame: pd.DataFrame, target_col: str) -> np.ndarray:
    """Hashes predictor rows so exact duplicate feature vectors stay in one partition."""
    x = frame.drop(columns=[target_col], errors="ignore")
    return pd.util.hash_pandas_object(x, index=False).to_numpy()


def make_partitions(frame: pd.DataFrame, target_col: str, seed: int):
    """Approximately 60/20/20 train/validation/test; identical feature rows never cross partitions."""
    y = frame[target_col].to_numpy()
    groups = feature_groups(frame, target_col)
    x_dummy = np.zeros((len(frame), 1), dtype=np.int8)

    n_pos_groups = len(set(groups[y == 1]))
    if n_pos_groups >= 10:
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        dev, test = next(outer.split(x_dummy, y, groups))
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1)
        tr_rel, va_rel = next(inner.split(x_dummy[dev], y[dev], groups[dev]))
        tr, va = dev[tr_rel], dev[va_rel]
        if set(groups[tr]) & set(groups[va]) or set(groups[tr]) & set(groups[test]) or set(groups[va]) & set(groups[test]):
            raise RuntimeError("Duplicate feature group crossed partitions")
    else:
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        dev, test = next(outer.split(x_dummy, y))
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 1)
        tr_rel, va_rel = next(inner.split(x_dummy[dev], y[dev]))
        tr, va = dev[tr_rel], dev[va_rel]

    indices = (tr, va, test)
    parts = [frame.iloc[idx].reset_index(drop=True) for idx in indices]
    return parts, indices


class TabularPreprocessor:
    """Training-only median imputation + standardization (numerics) and OHE (categoricals).
    Returns dense float32 arrays ready for both classical and PyTorch classifiers."""

    def __init__(self, num_cols: list[str], cat_cols: list[str], max_ohe_min_freq: float = 0.002):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.max_ohe_min_freq = max_ohe_min_freq
        self._ct: ColumnTransformer | None = None

    def _clean_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in self.num_cols:
            out[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
        for c in self.cat_cols:
            out[c] = df[c].where(df[c].notna(), "__MISSING__").astype(str)
        return out

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        clean = self._clean_frame(df)
        transformers = []
        if self.num_cols:
            num_pipe = Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ])
            transformers.append(("num", num_pipe, self.num_cols))
        if self.cat_cols:
            cat_pipe = Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=self.max_ohe_min_freq, sparse_output=False)),
            ])
            transformers.append(("cat", cat_pipe, self.cat_cols))
        self._ct = ColumnTransformer(transformers, remainder="drop")
        self._ct.fit(clean)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self._ct is not None
        arr = self._ct.transform(self._clean_frame(df))
        return np.asarray(arr, dtype=np.float32)

    def get_feature_names(self) -> list[str]:
        assert self._ct is not None
        try:
            return [str(x) for x in self._ct.get_feature_names_out()]
        except Exception:
            return []


class GeneratorSchema:
    """Training-only normal-quantile + exact categorical vocabulary schema for TabDDPM,
    supporting BOTH pure-numeric (0 categoricals) and mixed numeric+categorical datasets."""

    def fit(self, x: pd.DataFrame, num_cols: list[str], cat_cols: list[str], seed: int = 42) -> "GeneratorSchema":
        self.num = list(num_cols)
        self.cat = list(cat_cols)
        self.columns = self.num + self.cat
        if not self.num:
            raise ValueError("GeneratorSchema requires at least one numeric feature")

        # Numeric training-only median imputation + bounds + integer detection
        num_df = pd.DataFrame({c: pd.to_numeric(x[c], errors="coerce").replace([np.inf, -np.inf], np.nan) for c in self.num})
        self.medians = num_df.median().fillna(0.0).to_numpy(dtype=np.float64)
        filled = num_df.fillna(pd.Series(self.medians, index=self.num))
        self.bounds = (
            filled.min().to_numpy(dtype=np.float64),
            filled.max().to_numpy(dtype=np.float64),
        )
        self.integer_numeric = [
            c for c in self.num
            if filled[c].notna().all() and np.allclose(filled[c].to_numpy(), np.rint(filled[c].to_numpy()), atol=1e-6)
        ]

        n_q = max(10, min(1000, len(filled)))
        self.qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=seed)
        self.qt.fit(filled.to_numpy(dtype=np.float64))

        # Categorical vocabulary (empty lists when pure-numeric!)
        self.values = []
        self.cards = []
        for c in self.cat:
            s = x[c].where(x[c].notna(), "__MISSING__").astype(str)
            vals = np.sort(s.unique())
            self.values.append(vals)
            self.cards.append(len(vals))
        return self

    def impute_clean(self, x: pd.DataFrame) -> pd.DataFrame:
        """Returns training-imputed clean copy (no NaNs/Infs) preserving column types."""
        out = pd.DataFrame(index=x.index)
        for i, c in enumerate(self.num):
            s = pd.to_numeric(x[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            out[c] = s.fillna(self.medians[i]).astype(np.float32)
        for c in self.cat:
            out[c] = x[c].where(x[c].notna(), "__MISSING__").astype(str)
        return out[self.columns]

    def encode(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        clean = self.impute_clean(x)
        numbers = self.qt.transform(clean[self.num].to_numpy(dtype=np.float64)).astype(np.float32)
        if not self.cat:
            return numbers, np.zeros((len(clean), 0), dtype=np.int64)
        cat_arrays = []
        for c, vals in zip(self.cat, self.values):
            codes = pd.Categorical(clean[c], categories=vals).codes
            codes = np.where(codes < 0, 0, codes)
            cat_arrays.append(codes)
        categories = np.stack(cat_arrays, axis=1).astype(np.int64)
        return numbers, categories

    def decode(self, numbers: np.ndarray, categories: np.ndarray) -> pd.DataFrame:
        numbers = np.nan_to_num(numbers, nan=0.0, posinf=5.0, neginf=-5.0)
        inv = self.qt.inverse_transform(numbers.astype(np.float64))
        inv = np.clip(inv, self.bounds[0], self.bounds[1])
        res = pd.DataFrame(inv, columns=self.num)
        for col in self.integer_numeric:
            res[col] = np.rint(res[col])
        for c in self.num:
            res[c] = res[c].astype(np.float32)
        for i, (col, vals) in enumerate(zip(self.cat, self.values)):
            idx = np.clip(categories[:, i].astype(np.int64), 0, len(vals) - 1)
            res[col] = vals[idx]
        return res[self.columns]
