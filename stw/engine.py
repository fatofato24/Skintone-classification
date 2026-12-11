"""Train/eval loops shared by train.py and evaluate.py."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch

from . import metrics
from .losses import symmetric_kl


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (y_true, y_pred, probs[N,10], indices) all in dataset order of the loader."""
    model.eval()
    ys, ps, idx = [], [], []
    for x, y, i in loader:
        logits = model(x.to(device, non_blocking=True))
        ps.append(logits.float().softmax(dim=1).cpu().numpy()); ys.append(y.numpy()); idx.append(i.numpy())
    probs = np.concatenate(ps); y_true = np.concatenate(ys); idx = np.concatenate(idx)
    return y_true, probs.argmax(axis=1), probs, idx


def evaluate(model, loader, device, num_classes: int = 10) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    y_true, y_pred, probs, idx = predict(model, loader, device)
    return metrics.summarize(y_true, y_pred, num_classes), y_true, y_pred, probs


def predictions_frame(df: pd.DataFrame, y_true, y_pred, probs) -> pd.DataFrame:
    """Per-image predictions (MST 1..10) for later error / fairness analysis."""
    out = pd.DataFrame({"paths": df["paths"].tolist(), "new_tokens": df.get("new_tokens", pd.Series([None] * len(df))).tolist(),
                        "y_true": np.asarray(y_true) + 1, "y_pred": np.asarray(y_pred) + 1})
    for c in range(probs.shape[1]):
        out[f"p{c + 1}"] = probs[:, c]
    return out


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, grad_clip: float | None = 1.0,
                    consistency_weight: float = 0.0) -> float:
    """One epoch. With consistency_weight > 0 the loader must yield (view_a, view_b, y, idx): the loss is the mean
    supervised loss of both views + weight * symmetric KL between their predictions (lighting-consistency, V3/V4)."""
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        two = len(batch) == 4
        if consistency_weight > 0 and not two:
            raise ValueError("consistency_weight > 0 needs a two-view dataset (STWDataset(two_views=True))")
        if two:
            x, xb, y, _ = batch
            xb = xb.to(device, non_blocking=True)
        else:
            x, y, _ = batch
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            if two:
                out = model(torch.cat([x, xb]))
                la, lb = out[: x.size(0)], out[x.size(0):]
                loss = 0.5 * (criterion(la, y) + criterion(lb, y))
                if consistency_weight > 0:
                    loss = loss + consistency_weight * symmetric_kl(la, lb)
            else:
                loss = criterion(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += float(loss.detach()) * x.size(0); n += x.size(0)
    return total / max(n, 1)
