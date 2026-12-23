"""All fixed synthetic tabular generators:
- AGSS (DBSCAN density discovery + mixed/numeric within-cluster interpolation)
- Converged TabDDPM-MLP (ProbSpaceMLPDiffusion) & Transformer (FeatureDenoiser)
  supporting BOTH pure-numeric and mixed numeric+categorical datasets on MPS/CUDA/CPU
- Fixed CTGAN (defaulters-only raw, defaulters-only QuantileTransformer, all-rows rejection sampling)
- TVAE (defaulters-only)
"""

import contextlib
import os
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch import nn

from vendor.tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
from vendor.tab_ddpm.modules import MLPDiffusion, timestep_embedding

from .classifiers import selection_proxy
from .hardware import release_memory
from .preprocess import GeneratorSchema, TabularPreprocessor


# =====================================================================================
# 1. AGSS: DBSCAN DENSITY DISCOVERY & INTERPOLATION (MIXED OR PURE-NUMERIC)
# =====================================================================================
def _safe_jobs() -> int:
    c = os.cpu_count() or 4
    return max(1, min(c - 2, 8)) if c > 4 else max(1, c - 1)


def agss_discover(
    minority_clean: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int,
    quantile: float = 0.85,
    min_samples: int = 12,
    max_cluster_rows: int = 15_000,
):
    pre = TabularPreprocessor(num_cols, cat_cols).fit(minority_clean)
    encoded = pre.transform(minority_clean)
    # Cap PCA at <=30 components so DBSCAN stays well-conditioned and fast on 188-col AMEX
    if encoded.shape[1] > 2:
        max_k = min(30, encoded.shape[1] - 1, len(minority_clean) - 1)
        z = PCA(n_components=max_k, random_state=seed).fit_transform(encoded)
    else:
        z = encoded

    n_jobs = _safe_jobs()
    n_total = len(minority_clean)
    # Adapt min_samples gracefully for small minority classes (e.g., 295 training frauds)
    k = min(min_samples, max(3, n_total // 25))
    k = min(k, n_total)
    if k < 2:
        raise ValueError("Insufficient minority records for DBSCAN")

    if n_total > max_cluster_rows:
        # Prototype DBSCAN on deterministic 15k subset, then assign remaining points by nearest core neighbor within eps
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(n_total, size=max_cluster_rows, replace=False)
        z_sub = z[sub_idx]
        dists = NearestNeighbors(n_neighbors=k, n_jobs=n_jobs).fit(z_sub).kneighbors(z_sub)[0][:, -1]
        eps = max(float(np.quantile(dists, quantile)), 1e-6)
        sub_labels = DBSCAN(eps=eps, min_samples=k, n_jobs=n_jobs).fit_predict(z_sub)
        labels = np.full(n_total, -1, dtype=int)
        labels[sub_idx] = sub_labels
        core_mask = sub_labels >= 0
        if core_mask.any():
            core_idx = sub_idx[core_mask]
            core_lbl = sub_labels[core_mask]
            rest_mask = np.ones(n_total, dtype=bool)
            rest_mask[sub_idx] = False
            rest_idx = np.flatnonzero(rest_mask)
            nn_core = NearestNeighbors(n_neighbors=1, n_jobs=n_jobs).fit(z[core_idx])
            d_rest, i_rest = nn_core.kneighbors(z[rest_idx])
            assigned = np.where(d_rest[:, 0] <= eps, core_lbl[i_rest[:, 0]], -1)
            labels[rest_idx] = assigned
    else:
        dists = NearestNeighbors(n_neighbors=k, n_jobs=n_jobs).fit(z).kneighbors(z)[0][:, -1]
        eps = max(float(np.quantile(dists, quantile)), 1e-6)
        labels = DBSCAN(eps=eps, min_samples=k, n_jobs=n_jobs).fit_predict(z)

    keep = labels >= 0
    if keep.any():
        _, labels[keep] = np.unique(labels[keep], return_inverse=True)
        counts = np.bincount(labels[keep])
        weights = np.sqrt(counts) / np.sqrt(counts).sum()
    else:
        counts, weights = np.array([], dtype=int), np.array([])
    info = dict(
        eps=eps,
        min_samples=int(k),
        distance_quantile=float(quantile),
        pca_dimensions=int(z.shape[1]),
        n_clusters=int(len(counts)),
        cluster_counts=counts.tolist(),
        noise_count=int((~keep).sum()),
        noise_fraction=float((~keep).mean()),
        cluster_probabilities=weights.tolist(),
    )
    return labels, weights, info


def agss_interpolate(
    minority_clean: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    labels: np.ndarray,
    count: int,
    seed: int,
    curvature: float = 0.05,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clusters = sorted(set(labels) - {-1})
    if not clusters:
        # Fallback: treat all minority rows as 1 cluster so pipeline never crashes
        labels = np.zeros(len(minority_clean), dtype=int)
        clusters = [0]

    scaler = StandardScaler().fit(minority_clean[num_cols].to_numpy(dtype=np.float64))
    z = scaler.transform(minority_clean[num_cols].to_numpy(dtype=np.float64))
    pre = TabularPreprocessor(num_cols, cat_cols).fit(minority_clean)
    int_num = [
        c for c in num_cols
        if np.allclose(minority_clean[c].to_numpy(), np.rint(minority_clean[c].to_numpy()), atol=1e-6)
    ]
    lo = minority_clean[num_cols].min()
    hi = minority_clean[num_cols].max()

    n_jobs = _safe_jobs()
    enc_all = pre.transform(minority_clean)
    if enc_all.shape[1] > 30 and len(minority_clean) > 40:
        enc_all = PCA(n_components=30, random_state=seed).fit_transform(enc_all)

    quotas = rng.multinomial(count, np.ones(len(clusters)) / len(clusters))
    frames = []
    for cl, quota in zip(clusters, quotas):
        if quota == 0:
            continue
        ids = np.flatnonzero(labels == cl)
        if len(ids) > 15_000:
            ids = rng.choice(ids, size=15_000, replace=False)
        enc = enc_all[ids]
        k_nn = min(4, len(ids))
        neigh = NearestNeighbors(n_neighbors=k_nn, n_jobs=n_jobs).fit(enc).kneighbors(enc, return_distance=False)
        base = rng.integers(len(ids), size=quota)
        other = np.array([
            rng.choice(neigh[i][neigh[i] != i]) if len(neigh[i]) > 1 else i
            for i in base
        ])
        p, q = ids[base], ids[other]
        direction = z[q] - z[p]
        orth = rng.normal(size=direction.shape)
        nsq = (direction ** 2).sum(axis=1, keepdims=True)
        proj = np.divide((orth * direction).sum(axis=1, keepdims=True), nsq, out=np.zeros_like(nsq), where=nsq > 0)
        orth -= proj * direction
        nrm = np.linalg.norm(orth, axis=1, keepdims=True)
        orth = np.divide(orth, nrm, out=np.zeros_like(orth), where=nrm > 0)
        alpha = rng.random((quota, 1))
        pert = z[p] + alpha * direction + curvature * np.sin(np.pi * alpha) * np.sqrt(nsq) * orth
        frame = pd.DataFrame(scaler.inverse_transform(pert), columns=num_cols)
        for col in num_cols:
            frame[col] = frame[col].clip(float(lo[col]), float(hi[col]))
            if col in int_num:
                frame[col] = np.rint(frame[col])
            frame[col] = frame[col].astype(np.float32)
        for col in cat_cols:
            vp = minority_clean.iloc[p][col].to_numpy()
            vq = minority_clean.iloc[q][col].to_numpy()
            frame[col] = np.where(rng.random(quota) < alpha[:, 0], vq, vp)
        frames.append(frame[num_cols + cat_cols])
    return pd.concat(frames, ignore_index=True)


def select_agss_density(
    minority_clean: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    count: int,
    seed: int,
    pre: TabularPreprocessor,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
):
    """Selects DBSCAN distance quantile {0.65, 0.80, 0.95} strictly on validation AP."""
    best = None
    candidates = []
    for q in (0.65, 0.80, 0.95):
        labels, weights, info = agss_discover(minority_clean, num_cols, cat_cols, seed, quantile=q)
        if len(weights) == 0:
            candidates.append(dict(quantile=q, status="no_clusters", **info))
            continue
        syn = agss_interpolate(minority_clean, num_cols, cat_cols, labels, min(count, 25_000), seed)
        X_aug = np.vstack([Xtr, pre.transform(syn)])
        y_aug = np.r_[ytr, np.ones(len(syn), dtype=np.int8)]
        proxy = selection_proxy(seed).fit(X_aug, y_aug)
        ap = float(average_precision_score(yva, proxy.predict_proba(Xva)[:, 1]))
        candidates.append(dict(quantile=q, status="ok", validation_ap=ap, **info))
        if best is None or ap > best[0]:
            best = (ap, labels, weights, info)
    if best is None:
        # Safe fallback: keep all minority points in 1 cluster
        labels = np.zeros(len(minority_clean), dtype=int)
        weights = np.array([1.0], dtype=float)
        info = dict(eps=0.0, min_samples=1, distance_quantile=1.0, pca_dimensions=0,
                    n_clusters=1, cluster_counts=[len(minority_clean)], noise_count=0,
                    noise_fraction=0.0, cluster_probabilities=[1.0])
        return (labels, weights, info), candidates
    return best[1:], candidates


# =====================================================================================
# 2. CONVERGED TabDDPM (MLP & TRANSFORMER) FOR BOTH PURE-NUMERIC & MIXED DATA
# =====================================================================================
class ProbSpaceMLPDiffusion(nn.Module):
    """Probability-space categorical input adapter for official MLPDiffusion.
    Handles pure-numeric datasets (cat_dim == 0) seamlessly."""

    def __init__(self, numeric_count: int, d_in: int, num_classes: int, d_layers=(256, 256), dim_t: int = 128):
        super().__init__()
        self.numeric_count = numeric_count
        self.has_cat = d_in > numeric_count
        self.mlp = MLPDiffusion(d_in, num_classes, True, dict(d_layers=list(d_layers), dropout=0.0), dim_t=dim_t)

    def forward(self, x, timesteps, y=None):
        if self.has_cat:
            num = x[:, : self.numeric_count]
            cat_prob = x[:, self.numeric_count :].exp()
            x = torch.cat([num, cat_prob], dim=1)
        return self.mlp(x, timesteps, y=y)


class FeatureTokenDenoiser(nn.Module):
    """One token per original feature (Transformer denoiser), supporting 0 or more categoricals."""

    def __init__(self, numeric_count: int, cardinalities: list[int], clusters: int, width: int = 32):
        super().__init__()
        self.numeric_count = numeric_count
        self.cardinalities = list(cardinalities)
        self.numeric_weight = nn.Parameter(torch.randn(numeric_count, width) * 0.02)
        self.numeric_bias = nn.Parameter(torch.zeros(numeric_count, width))
        self.category_embeddings = nn.ParameterList(
            [nn.Parameter(torch.randn(k, width) * 0.02) for k in self.cardinalities]
        )
        n_tokens = numeric_count + len(self.cardinalities)
        self.position = nn.Parameter(torch.randn(n_tokens, width) * 0.02)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.condition = nn.Embedding(clusters, width)
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.numeric_head = nn.Linear(width, 1)
        self.category_heads = nn.ModuleList([nn.Linear(width, k) for k in self.cardinalities])

    def forward(self, x, timesteps, y=None):
        numbers = x[:, : self.numeric_count]
        numeric_tokens = numbers.unsqueeze(-1) * self.numeric_weight + self.numeric_bias
        if self.cardinalities:
            categorical = x[:, self.numeric_count :].split(self.cardinalities, dim=1)
            cat_tokens = torch.stack(
                [vals.exp() @ w for vals, w in zip(categorical, self.category_embeddings)],
                dim=1,
            )
            tokens = torch.cat([numeric_tokens, cat_tokens], dim=1)
        else:
            tokens = numeric_tokens
        cond = self.time(timestep_embedding(timesteps, self.position.shape[1]))
        if y is not None:
            cond = cond + self.condition(y.long().view(-1))
        hidden = self.encoder(tokens + self.position + cond.unsqueeze(1))
        num_out = self.numeric_head(hidden[:, : self.numeric_count]).squeeze(-1)
        if not self.cardinalities:
            return num_out
        cat_out = [head(hidden[:, self.numeric_count + i]) for i, head in enumerate(self.category_heads)]
        return torch.cat([num_out, *cat_out], dim=1)


class BoundedMixedDiffusion(GaussianMultinomialDiffusion):
    """Device-safe (MPS/CUDA/CPU) bounded diffusion supporting both pure-numeric and mixed schemas."""

    def gaussian_p_mean_variance(self, model_output, x, t, **kwargs):
        result = super().gaussian_p_mean_variance(model_output, x, t, **kwargs)
        clean = result["pred_xstart"].clamp(self.clean_lower, self.clean_upper)
        result["mean"] = self.gaussian_q_posterior_mean_variance(clean, x, t)[0]
        result["pred_xstart"] = clean
        return result

    def mixed_loss(self, x, out_dict):
        loss_multi, loss_gauss = super().mixed_loss(x, out_dict)
        return loss_multi.to(x.device), loss_gauss.to(x.device)


def _train_sample_diffusion_on_device(
    fitting_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    count: int,
    seed: int,
    device: torch.device,
    backbone: str = "mlp",
    labels: Optional[np.ndarray] = None,
    probabilities: Optional[np.ndarray] = None,
    epochs: int = 600,
    steps: int = 100,
    batch_size: int = 256,
    lr: float = 2e-3,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    schema = GeneratorSchema().fit(fitting_df, num_cols, cat_cols, seed=seed)
    numbers, categories = schema.encode(fitting_df)
    x_arr = np.concatenate([numbers, categories], axis=1) if categories.shape[1] else numbers
    x_train = torch.tensor(x_arr, dtype=torch.float32, device=device)
    lbl = np.zeros(len(fitting_df), dtype=np.int64) if labels is None else np.asarray(labels, dtype=np.int64)
    y_train = torch.tensor(lbl, dtype=torch.long, device=device)

    n_num = numbers.shape[1]
    cards = np.asarray(schema.cards, dtype=np.int64) if schema.cards else np.asarray([0], dtype=np.int64)
    dim = n_num + sum(schema.cards)
    n_clusters = int(lbl.max()) + 1

    if backbone == "mlp":
        denoiser = ProbSpaceMLPDiffusion(n_num, dim, n_clusters, d_layers=(256, 256), dim_t=128).to(device)
    else:
        # On high-dimensional datasets (>60 features like Home Credit / AMEX), keep width=24 for fast MPS attention
        width = 24 if (n_num + len(schema.cards)) > 60 else 32
        denoiser = FeatureTokenDenoiser(n_num, schema.cards, n_clusters, width=width).to(device)

    model = BoundedMixedDiffusion(
        cards,
        n_num,
        denoiser,
        num_timesteps=steps,
        multinomial_loss_type="vb_stochastic",
        scheduler="cosine",
        device=device,
    ).to(device)
    model.clean_lower = torch.tensor(
        schema.qt.transform(schema.bounds[0][None, :])[0], dtype=torch.float32, device=device
    )
    model.clean_upper = torch.tensor(
        schema.qt.transform(schema.bounds[1][None, :])[0], dtype=torch.float32, device=device
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    eff_bs = min(batch_size, max(8, len(x_train) // 2))
    # Normalize epoch count to a consistent gradient-step budget when epochs >= 30 (full/fast modes)
    # so tiny minority sets (e.g., 295 frauds) actually converge AND huge minority sets (71k AMEX)
    # don't waste hours on 160k+ redundant steps. Smoke mode (epochs < 30) runs exact epochs.
    steps_per_ep = max(1, len(x_train) // eff_bs)
    if epochs >= 30:
        target_steps = 14_000 if backbone == "mlp" else 4_000
        eff_epochs = int(np.clip(round(target_steps / steps_per_ep), 35, 3000 if backbone == "mlp" else 800))
    else:
        eff_epochs = epochs

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(eff_epochs, 1), eta_min=1e-5)

    t0 = time.time()
    model.train()
    last_num = last_cat = 0.0
    total_grad_steps = 0
    for _ in range(eff_epochs):
        perm = torch.randperm(len(x_train), device=device)
        ns = cs = 0.0
        n_seen = 0
        for idx in perm.split(eff_bs):
            if len(idx) < 2:
                continue
            cat_l, num_l = model.mixed_loss(x_train[idx], {"y": y_train[idx]})
            loss = cat_l + num_l
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite diffusion loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ns += float(num_l.item()) * len(idx)
            cs += float(cat_l.item()) * len(idx)
            n_seen += len(idx)
            total_grad_steps += 1
        sched.step()
        last_num = ns / max(n_seen, 1)
        last_cat = cs / max(n_seen, 1)
    train_sec = time.time() - t0

    probs = np.asarray([1.0] if probabilities is None else probabilities, dtype=np.float32)
    probs = probs / probs.sum()
    y_dist = torch.tensor(probs, dtype=torch.float32, device=device)

    model.eval()
    frames = []
    sample_bs = 512 if backbone == "transformer" and dim > 60 else 2048
    with torch.no_grad(), open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        torch.manual_seed(seed + 1000)
        for start in range(0, count, sample_bs):
            sz = min(sample_bs, count - start)
            vals, _ = model.sample(sz, y_dist)
            arr = vals.cpu().numpy()
            cats_out = arr[:, n_num:].astype(np.int64) if schema.cards else np.zeros((sz, 0), dtype=np.int64)
            frames.append(schema.decode(arr[:, :n_num], cats_out))

    syn = pd.concat(frames, ignore_index=True)
    info = dict(
        backbone=backbone,
        device_used=str(device),
        epochs=eff_epochs,
        total_grad_steps=total_grad_steps,
        train_seconds=round(train_sec, 2),
        final_numeric_mse=round(last_num, 4),
        final_categorical_vb=round(last_cat, 4),
        final_total_loss=round(last_num + last_cat, 4),
    )
    del model, denoiser, x_train, y_train
    release_memory()
    return syn, info


def train_and_sample_diffusion(
    fitting_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    count: int,
    seed: int,
    device: torch.device,
    **kwargs,
):
    """Runs TabDDPM on preferred device (MPS/CUDA/CPU) with automatic CPU fallback on MPS error."""
    try:
        return _train_sample_diffusion_on_device(fitting_df, num_cols, cat_cols, count, seed, device, **kwargs)
    except Exception as e:
        if device.type != "cpu":
            print(f"  [diffusion] {device} error ({e}); retrying cleanly on CPU...", flush=True)
            release_memory()
            return _train_sample_diffusion_on_device(
                fitting_df, num_cols, cat_cols, count, seed, torch.device("cpu"), **kwargs
            )
        raise


# =====================================================================================
# 3. FIXED CTGAN & TVAE (NO LABEL CORRUPTION, HANDLES PURE-NUMERIC & MIXED)
# =====================================================================================
def _clean_ctgan_output(g: pd.DataFrame, schema: GeneratorSchema) -> pd.DataFrame:
    out = pd.DataFrame(index=g.index)
    for i, col in enumerate(schema.num):
        s = pd.to_numeric(g[col], errors="coerce").fillna(schema.medians[i])
        s = s.clip(schema.bounds[0][i], schema.bounds[1][i])
        if col in schema.integer_numeric:
            s = np.rint(s)
        out[col] = s.astype(np.float32)
    for i, col in enumerate(schema.cat):
        valid = set(schema.values[i])
        fallback = schema.values[i][0]
        s = g[col].astype(str)
        out[col] = s.where(s.isin(valid), fallback)
    return out[schema.columns]


def _make_ctgan(epochs: int, batch_size: int, use_cuda: bool):
    from ctgan import CTGAN
    try:
        return CTGAN(epochs=epochs, batch_size=batch_size, verbose=False, enable_gpu=use_cuda)
    except TypeError:
        return CTGAN(epochs=epochs, batch_size=batch_size, verbose=False, cuda=use_cuda)


def _make_tvae(epochs: int, batch_size: int, use_cuda: bool):
    from ctgan import TVAE
    try:
        return TVAE(epochs=epochs, batch_size=batch_size, enable_gpu=use_cuda)
    except TypeError:
        try:
            return TVAE(epochs=epochs, batch_size=batch_size, cuda=use_cuda)
        except TypeError:
            return TVAE(epochs=epochs, batch_size=batch_size)


def fit_sample_ctgan_defaulters(
    minority_raw: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    count: int,
    seed: int,
    epochs: int = 150,
    use_qt: bool = False,
    max_fit_rows: int = 20_000,
) -> tuple[pd.DataFrame, dict]:
    schema = GeneratorSchema().fit(minority_raw, num_cols, cat_cols, seed=seed)
    clean = schema.impute_clean(minority_raw)
    if len(clean) > max_fit_rows:
        clean = clean.sample(n=max_fit_rows, random_state=seed).reset_index(drop=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_cuda = torch.cuda.is_available()
    # CTGAN requires batch_size divisible by pac (10); adapt bs & epochs to consistent step budget
    if len(clean) < 1000:
        bs = max(20, min(50, (len(clean) // 10) * 10))
    else:
        bs = max(50, min(500 if len(clean) >= 10_000 else 250, (len(clean) // 20) * 10))
    bs = max(10, (bs // 10) * 10)
    steps_per_ep = max(1, len(clean) // bs)
    eff_epochs = int(np.clip(round(3_500 / steps_per_ep), 50, 300)) if epochs >= 20 else epochs

    fit_df = clean.copy()
    qt = None
    if use_qt:
        qt = QuantileTransformer(n_quantiles=min(1000, len(clean)), output_distribution="normal", random_state=seed)
        fit_df[num_cols] = qt.fit_transform(clean[num_cols].to_numpy(dtype=np.float64)).astype(np.float32)

    t0 = time.time()
    model = _make_ctgan(eff_epochs, bs, use_cuda)
    model.fit(fit_df, cat_cols)
    fit_s = time.time() - t0

    raw_syn = model.sample(count)
    if qt is not None:
        raw_syn[num_cols] = qt.inverse_transform(raw_syn[num_cols].to_numpy(dtype=np.float64))
    syn = _clean_ctgan_output(raw_syn, schema)
    del model
    release_memory()
    return syn, dict(epochs=eff_epochs, batch_size=bs, fit_rows=len(clean), use_qt=use_qt, train_seconds=round(fit_s, 2))


def fit_sample_tvae_defaulters(
    minority_raw: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    count: int,
    seed: int,
    epochs: int = 150,
    max_fit_rows: int = 20_000,
) -> tuple[pd.DataFrame, dict]:
    schema = GeneratorSchema().fit(minority_raw, num_cols, cat_cols, seed=seed)
    clean = schema.impute_clean(minority_raw)
    if len(clean) > max_fit_rows:
        clean = clean.sample(n=max_fit_rows, random_state=seed).reset_index(drop=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_cuda = torch.cuda.is_available()
    bs = max(20, min(500 if len(clean) >= 10_000 else 250, (len(clean) // 20) * 10))
    steps_per_ep = max(1, len(clean) // bs)
    eff_epochs = int(np.clip(round(3_500 / steps_per_ep), 50, 300)) if epochs >= 20 else epochs

    t0 = time.time()
    model = _make_tvae(eff_epochs, bs, use_cuda)
    model.fit(clean, cat_cols)
    fit_s = time.time() - t0

    syn = _clean_ctgan_output(model.sample(count), schema)
    del model
    release_memory()
    return syn, dict(epochs=eff_epochs, batch_size=bs, fit_rows=len(clean), train_seconds=round(fit_s, 2))


def fit_all_rows_ctgan(
    train_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    seed: int,
    epochs: int = 80,
    max_fit_rows: int = 50_000,
):
    """Fits all-rows CTGAN while preserving the EXACT training class prior.
    Only subsamples to max_fit_rows when exact stratified subsampling retains >=250 positives
    (preventing prior inflation on ultra-imbalanced datasets such as 0.17% creditcard_fraud)."""
    schema = GeneratorSchema().fit(train_df[num_cols + cat_cols], num_cols, cat_cols, seed=seed)
    clean = schema.impute_clean(train_df[num_cols + cat_cols])
    clean[target_col] = train_df[target_col].to_numpy().astype(int)

    pos = clean[clean[target_col] == 1]
    neg = clean[clean[target_col] == 0]
    frac = max_fit_rows / max(1, len(clean))
    exact_n_pos = int(round(len(pos) * frac))
    if len(clean) > max_fit_rows and exact_n_pos >= 250:
        n_pos = min(len(pos), exact_n_pos)
        n_neg = min(len(neg), max(max_fit_rows - n_pos, 1000))
        fit_sub = pd.concat(
            [pos.sample(n=n_pos, random_state=seed), neg.sample(n=n_neg, random_state=seed)],
            ignore_index=True,
        ).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    else:
        fit_sub = clean

    torch.manual_seed(seed)
    np.random.seed(seed)
    use_cuda = torch.cuda.is_available()
    bs = max(20, min(500, (len(fit_sub) // 20) * 10))
    bs = max(10, (bs // 10) * 10)
    steps_per_ep = max(1, len(fit_sub) // bs)
    eff_epochs = int(np.clip(round(5_000 / steps_per_ep), 30, 100)) if epochs >= 20 else epochs
    t0 = time.time()
    model = _make_ctgan(eff_epochs, bs, use_cuda)
    model.fit(fit_sub, list(cat_cols) + [target_col])
    fit_s = time.time() - t0
    return model, schema, dict(epochs=eff_epochs, batch_size=bs, fit_rows=len(fit_sub), train_seconds=round(fit_s, 2))


def sample_ctgan_rejection(
    model,
    schema: GeneratorSchema,
    target_col: str,
    needed: int,
    max_batches: int = 10,
) -> tuple[pd.DataFrame, float]:
    """Pure rejection sampling: keeps ONLY rows where generated target == 1 (zero forced-label corruption).
    Bounds total draws so ultra-rare positive classes (e.g., 0.17% fraud) never stall overnight runs."""
    kept = []
    drawn = kept_n = 0
    batch_n = min(max(int(needed * 1.5), 4000), 80_000)
    for _ in range(max_batches):
        raw = model.sample(batch_n, condition_column=target_col, condition_value=1)
        drawn += len(raw)
        pos = raw[pd.to_numeric(raw[target_col], errors="coerce").fillna(0).round().astype(int) == 1]
        kept_n += len(pos)
        if len(pos):
            kept.append(pos)
        if kept_n >= needed:
            break
    acc_rate = kept_n / max(drawn, 1)
    if kept_n == 0:
        for _ in range(max_batches):
            raw = model.sample(batch_n)
            pos = raw[pd.to_numeric(raw[target_col], errors="coerce").fillna(0).round().astype(int) == 1]
            if len(pos):
                kept.append(pos)
                kept_n += len(pos)
            if kept_n >= needed:
                break
    if not kept:
        return pd.DataFrame(columns=schema.columns), float(acc_rate)
    out = pd.concat(kept, ignore_index=True)
    if len(out) < needed:
        out = out.sample(n=needed, replace=True, random_state=42).reset_index(drop=True)
    else:
        out = out.iloc[:needed].reset_index(drop=True)
    return _clean_ctgan_output(out, schema), float(acc_rate)
