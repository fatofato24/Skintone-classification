"""Torch-only checks of the new losses (skipped where torch is missing). Run on Colab: python -m pytest tests -q"""
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from stw.losses import SoftOrdinalCE, build_loss, soft_targets, symmetric_kl  # noqa: E402


def test_soft_targets_shape_and_peak():
    q = soft_targets(torch.tensor([0, 4, 9]), 10, 1.0)
    assert q.shape == (3, 10) and torch.allclose(q.sum(1), torch.ones(3))
    assert q.argmax(1).tolist() == [0, 4, 9]
    assert q[1, 3] == q[1, 5] and q[1, 4] > q[1, 3] > q[1, 0]       # symmetric, decays with distance


def test_soft_ordinal_prefers_near_misses():
    loss = SoftOrdinalCE(10, 1.0)
    target = torch.tensor([4])
    near = torch.full((1, 10), -5.0); near[0, 3] = 5.0               # confident, off by one
    far = torch.full((1, 10), -5.0); far[0, 9] = 5.0                 # confident, off by five
    assert loss(near, target) < loss(far, target)
    ce = F.cross_entropy(near, target)
    assert abs(float(SoftOrdinalCE(10, 1e-3)(near, target)) - float(ce)) < 1e-3   # sigma -> 0 recovers CE


def test_symmetric_kl():
    a = torch.randn(5, 10)
    assert float(symmetric_kl(a, a)) < 1e-6
    assert float(symmetric_kl(a, torch.randn(5, 10))) > 0


def test_build_loss_names():
    import numpy as np
    assert isinstance(build_loss("soft_ordinal", np.ones(10), 10, "argmax", 1.0), SoftOrdinalCE)
