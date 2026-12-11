"""Numpy/pandas metrics for the lighting-robustness study (no torch needed, unit-tested).

All class values are MST indices (any consistent offset works; only differences matter).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def prediction_shift(base_pred, pert_pred) -> dict:
    """How much predictions move when only the lighting changes. Positive signed shift = predicted darker."""
    b = np.asarray(base_pred, dtype=float)
    p = np.asarray(pert_pred, dtype=float)
    return {"flip_rate": float(np.mean(b != p)),
            "mean_abs_shift": float(np.mean(np.abs(p - b))),
            "mean_signed_shift": float(np.mean(p - b))}


def identity_consistency(tokens, values, min_images: int = 2) -> dict:
    """Spread of predictions across the photos of the SAME person (one true label per person, so spread = error).

    `values` = predicted class (argmax) or expected class (soft). Only people with >= min_images photos count.
    Lower is better. mean_std: average within-person standard deviation; mean_abs_dev: average distance to the person's
    median prediction; frac_identical: share of people whose photos all get the same prediction.
    """
    df = pd.DataFrame({"t": list(tokens), "v": np.asarray(values, dtype=float)})
    sizes = df.groupby("t")["v"].size()
    keep = sizes[sizes >= min_images].index
    d = df[df["t"].isin(keep)]
    if d.empty:
        return {"n_ids": 0, "n_images": 0, "mean_std": float("nan"), "mean_abs_dev": float("nan"), "frac_identical": float("nan")}
    g = d.groupby("t")["v"]
    dev = (d["v"] - g.transform("median")).abs().groupby(d["t"]).mean()
    return {"n_ids": int(len(keep)), "n_images": int(len(d)),
            "mean_std": float(g.std(ddof=0).mean()),
            "mean_abs_dev": float(dev.mean()),
            "frac_identical": float((g.nunique() == 1).mean())}


def expected_calibration_error(probs, y_true, n_bins: int = 15) -> float:
    """Standard ECE: weighted gap between confidence and accuracy over equal-width confidence bins."""
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y_true)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def expected_class(probs) -> np.ndarray:
    """Soft prediction: probability-weighted class index (0..C-1)."""
    probs = np.asarray(probs, dtype=float)
    return probs @ np.arange(probs.shape[1])
