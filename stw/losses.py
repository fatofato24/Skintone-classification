"""Losses evaluated in the paper: CE, class-weighted CE and ordinal CE.

Ordinal CE (paper, Section 4.2):  L = (1 + (y_hat - y)^2 / C) * CE,   C = 10 classes.
The paper does not say whether y_hat is the arg-max prediction or a soft expectation; we use the
arg-max class index and treat the factor as a constant (no gradient through it). This is an
interpretation, flagged in README; `ordinal_mode: expected` switches to the soft expected class.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalCE(nn.Module):
    def __init__(self, num_classes: int = 10, weight: torch.Tensor | None = None, mode: str = "argmax"):
        super().__init__()
        self.C = num_classes
        self.mode = mode
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        with torch.no_grad():
            if self.mode == "argmax":
                y_hat = logits.argmax(dim=1).float()
            elif self.mode == "expected":
                y_hat = (logits.softmax(dim=1) * torch.arange(self.C, device=logits.device)).sum(dim=1)
            else:
                raise ValueError(f"unknown ordinal mode {self.mode}")
            factor = 1.0 + (y_hat - target.float()) ** 2 / self.C
        return (factor * ce).mean()


def soft_targets(target: torch.Tensor, num_classes: int = 10, sigma: float = 1.0) -> torch.Tensor:
    """Gaussian label distribution centred on the true class: neighbours get partial credit, far classes ~none."""
    k = torch.arange(num_classes, device=target.device, dtype=torch.float32)[None, :]
    q = torch.exp(-0.5 * ((k - target.float()[:, None]) / sigma) ** 2)
    return q / q.sum(dim=1, keepdim=True)


class SoftOrdinalCE(nn.Module):
    """Cross-entropy against Gaussian soft labels (our variant V2). sigma -> 0 recovers plain CE."""

    def __init__(self, num_classes: int = 10, sigma: float = 1.0):
        super().__init__()
        self.C, self.sigma = num_classes, sigma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        q = soft_targets(target, self.C, self.sigma)
        return -(q * F.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()


def symmetric_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Consistency term: 0.5*(KL(a||b)+KL(b||a)) between the two predicted distributions, averaged over the batch."""
    la, lb = F.log_softmax(logits_a.float(), dim=1), F.log_softmax(logits_b.float(), dim=1)
    kl_ab = (la.exp() * (la - lb)).sum(dim=1)
    kl_ba = (lb.exp() * (lb - la)).sum(dim=1)
    return (0.5 * (kl_ab + kl_ba)).mean()


def inverse_frequency_weights(class_counts: np.ndarray) -> torch.Tensor:
    """w_i = N / (C * n_i) (same form as the paper's metric weights); empty classes get weight 0."""
    counts = np.asarray(class_counts, dtype=float)
    present = counts > 0
    w = np.zeros_like(counts)
    w[present] = counts.sum() / (present.sum() * counts[present])
    return torch.tensor(w, dtype=torch.float32)


def build_loss(name: str, class_counts: np.ndarray, num_classes: int = 10, ordinal_mode: str = "argmax",
               soft_sigma: float = 1.0) -> nn.Module:
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=inverse_frequency_weights(class_counts))
    if name == "ordinal_ce":
        return OrdinalCE(num_classes, None, ordinal_mode)
    if name == "soft_ordinal":
        return SoftOrdinalCE(num_classes, soft_sigma)
    if name == "weighted_ordinal_ce":
        return OrdinalCE(num_classes, inverse_frequency_weights(class_counts), ordinal_mode)
    raise ValueError(f"unknown loss '{name}'")
