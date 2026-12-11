"""Metrics used by the STW paper (numpy only, no torch dependency).

Labels here are 0-indexed (MST 1..10 -> 0..9). Conversion happens in the data layer.

Paper definitions (Section 4.2):
  * bAcc   : balanced accuracy (mean per-class recall).
  * OOAcc  : off-by-one accuracy, i.e. fraction with |y - y_hat| <= 1.
  * wOOAcc : inverse-frequency weighted average of class-specific OOAcc,
             w_i = N / (C * n_i),  wOOAcc = sum_i w_i OOAcc_i / sum_i w_i.
For external datasets (MSTE, CCv2, FACET) the paper reports plain Acc and OOAcc.
"""
from __future__ import annotations

import numpy as np

NUM_CLASSES = 10


def confusion_matrix(y_true, y_pred, num_classes: int = NUM_CLASSES) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_recall(y_true, y_pred, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Exact-match recall per class; NaN for classes absent from y_true."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    n = cm.sum(axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.diag(cm) / n, np.nan)


def per_class_off_by_one(y_true, y_pred, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Eq. (2): class-specific off-by-one accuracy; NaN for classes absent from y_true."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    hit = (np.abs(y_true - y_pred) <= 1).astype(float)
    out = np.full(num_classes, np.nan)
    for c in range(num_classes):
        m = y_true == c
        if m.any():
            out[c] = hit[m].mean()
    return out


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def off_by_one_accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    return float((np.abs(y_true - y_pred) <= 1).mean())


def balanced_accuracy(y_true, y_pred, num_classes: int = NUM_CLASSES) -> float:
    r = per_class_recall(y_true, y_pred, num_classes)
    return float(np.nanmean(r))


def weighted_off_by_one_accuracy(y_true, y_pred, num_classes: int = NUM_CLASSES, mode: str = "paper") -> float:
    """Weighted off-by-one accuracy. Only classes present in y_true contribute (C = number present).

    mode="paper": Eq. (1)-(2) taken literally, sum_i w_i OOAcc_i / sum_i w_i with w_i = N/(C n_i).
        Because OOAcc_i is already a per-class rate, this weights rare classes AGAIN (~1/n_i), so it
        is not the plain class-average.
    mode="macro": unweighted mean of the per-class OOAcc (what per-sample inverse-frequency weighting
        of the hits would give).
    The paper's text is ambiguous about which one it computes; we report both (see README).
    """
    y_true = np.asarray(y_true, dtype=int)
    oo = per_class_off_by_one(y_true, y_pred, num_classes)
    counts = np.bincount(y_true, minlength=num_classes).astype(float)
    present = counts > 0
    if mode == "macro":
        return float(oo[present].mean())
    if mode != "paper":
        raise ValueError(f"unknown mode {mode}")
    n_total, c_present = counts.sum(), present.sum()
    w = np.zeros(num_classes)
    w[present] = n_total / (c_present * counts[present])
    return float((w[present] * oo[present]).sum() / w[present].sum())


def mean_absolute_error(y_true, y_pred) -> float:
    """MAE in MST levels (useful for ordinal analysis; not reported in the paper)."""
    return float(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float)).mean())


def summarize(y_true, y_pred, num_classes: int = NUM_CLASSES) -> dict:
    """All metrics at once. JSON-serialisable."""
    return {
        "n": int(len(y_true)),
        "acc": accuracy(y_true, y_pred),
        "ooacc": off_by_one_accuracy(y_true, y_pred),
        "bacc": balanced_accuracy(y_true, y_pred, num_classes),
        "wooacc": weighted_off_by_one_accuracy(y_true, y_pred, num_classes, "paper"),
        "wooacc_macro": weighted_off_by_one_accuracy(y_true, y_pred, num_classes, "macro"),
        "mae": mean_absolute_error(y_true, y_pred),
        "per_class_recall": [None if np.isnan(v) else float(v) for v in per_class_recall(y_true, y_pred, num_classes)],
        "per_class_ooacc": [None if np.isnan(v) else float(v) for v in per_class_off_by_one(y_true, y_pred, num_classes)],
        "confusion_matrix": confusion_matrix(y_true, y_pred, num_classes).tolist(),
    }
