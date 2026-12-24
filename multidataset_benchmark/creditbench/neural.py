"""PyTorch Tabular MLP & Feature-Token Transformer classifiers optimized for Apple Silicon MPS."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .hardware import release_memory
from .metrics import compute_metrics, select_validation_threshold

DL_MODELS = ("mlp_classifier", "transformer_classifier")


class TabularMLP(nn.Module):
    """Compact 2-hidden-layer MLP (128 -> 64) with LayerNorm + Dropout(0.2)."""

    def __init__(self, n_features: int, hidden: tuple[int, int] = (128, 64), dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden[0]),
            nn.LayerNorm(hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.LayerNorm(hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TabularTransformer(nn.Module):
    """Feature-token Transformer for tabular risk classification.
    Uses 1 token per feature up to 48 features; on wide OHE matrices (>48 cols such as
    Home Credit or AMEX), projects into 32 learned patch tokens so self-attention stays
    fast and memory-bounded on Apple Silicon MPS."""

    def __init__(self, n_features: int, width: int = 32, heads: int = 4, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.n_features = n_features
        self.width = width
        if n_features <= 48:
            self.mode = "per_feature"
            self.n_tokens = n_features
            self.weight = nn.Parameter(torch.randn(n_features, width) * 0.02)
            self.bias = nn.Parameter(torch.zeros(n_features, width))
        else:
            self.mode = "grouped_tokens"
            self.n_tokens = 32
            self.patch_size = int(np.ceil(n_features / self.n_tokens))
            self.padded_dim = self.n_tokens * self.patch_size
            self.patch_proj = nn.Linear(self.patch_size, width)

        self.position = nn.Parameter(torch.randn(1, self.n_tokens, width) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=2 * width,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "per_feature":
            tokens = x.unsqueeze(-1) * self.weight + self.bias
        else:
            if x.shape[1] < self.padded_dim:
                pad = torch.zeros(x.shape[0], self.padded_dim - x.shape[1], device=x.device, dtype=x.dtype)
                x = torch.cat([x, pad], dim=1)
            tokens = self.patch_proj(x.view(x.shape[0], self.n_tokens, self.patch_size))
        hidden = self.encoder(tokens + self.position)
        pooled = self.norm(hidden.mean(dim=1))
        return self.head(pooled).squeeze(-1)


def _build_model(model_name: str, n_features: int) -> nn.Module:
    if model_name == "mlp_classifier":
        return TabularMLP(n_features)
    if model_name == "transformer_classifier":
        return TabularTransformer(n_features)
    raise ValueError(f"Unknown neural model: {model_name}")


@torch.no_grad()
def _predict_probs(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(X), batch_size):
        xb = torch.tensor(X[start : start + batch_size], dtype=torch.float32, device=device)
        logits = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def _fit_neural_on_device(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    device: torch.device,
    lr: float = 1e-3,
    batch_size: int = 512,
    epochs: int = 80,
    patience: int = 12,
    weight_decay: float = 1e-4,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _build_model(model_name, X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    ds_tr = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    eff_bs = min(batch_size, max(32, len(X_tr) // 4))
    loader = DataLoader(ds_tr, batch_size=eff_bs, shuffle=True, drop_last=False)

    t0 = time.time()
    best_ap = -1.0
    best_state = None
    best_epoch = 0
    stale = 0

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {model_name} at epoch {ep}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        va_prob = _predict_probs(model, X_va, device)
        va_ap = float(average_precision_score(y_va, va_prob)) if y_va.any() else 0.0
        if va_ap > best_ap + 1e-5:
            best_ap = va_ap
            best_epoch = ep
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    train_sec = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    va_prob = _predict_probs(model, X_va, device)
    te_prob = _predict_probs(model, X_te, device)
    cutoff = select_validation_threshold(y_va, va_prob)
    m_val = compute_metrics(y_te, te_prob, cutoff)
    m_05 = compute_metrics(y_te, te_prob, 0.50)

    del model, opt, loader, ds_tr
    release_memory()

    return dict(
        model=model_name,
        device_used=str(device),
        lr=float(lr),
        batch_size=int(eff_bs),
        best_epoch=int(best_epoch),
        best_val_ap=float(best_ap),
        cutoff=float(cutoff),
        train_seconds=round(train_sec, 2),
        average_precision=m_val["average_precision"],
        roc_auc=m_val["roc_auc"],
        f1_val_cutoff=m_val["f1"],
        precision_val_cutoff=m_val["precision"],
        recall_val_cutoff=m_val["recall"],
        accuracy_val_cutoff=m_val["accuracy"],
        balanced_accuracy_val_cutoff=m_val["balanced_accuracy"],
        queue_rate_val_cutoff=m_val["queue_rate"],
        f1_05=m_05["f1"],
        precision_05=m_05["precision"],
        recall_05=m_05["recall"],
    )


def fit_neural_classifier(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    device: torch.device,
    **kwargs,
) -> dict[str, Any]:
    """Runs neural training on preferred device (MPS/CUDA/CPU) with automatic CPU fallback."""
    try:
        return _fit_neural_on_device(model_name, X_tr, y_tr, X_va, y_va, X_te, y_te, seed, device, **kwargs)
    except Exception as e:
        if device.type != "cpu":
            print(f"  [neural/{model_name}] {device} error ({e}); retrying on CPU...", flush=True)
            release_memory()
            return _fit_neural_on_device(
                model_name, X_tr, y_tr, X_va, y_va, X_te, y_te, seed, torch.device("cpu"), **kwargs
            )
        raise
