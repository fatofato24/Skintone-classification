import random

import numpy as np

from stw import lighting


def _img(v=(120, 100, 80)):
    return np.full((8, 8, 3), v, dtype=np.uint8)


def test_identity_is_noop():
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    assert np.array_equal(lighting.apply_lighting(img), img)


def test_gain_and_gamma_direction():
    img = _img()
    assert lighting.apply_lighting(img, gain=0.6).mean() < img.mean() < lighting.apply_lighting(img, gain=1.4).mean()
    assert lighting.apply_lighting(img, gamma=0.7).mean() > img.mean() > lighting.apply_lighting(img, gamma=1.5).mean()


def test_warm_moves_red_up_blue_down_green_unchanged():
    img = _img()
    w = lighting.apply_lighting(img, temp=1.15)
    assert w[..., 0].mean() > img[..., 0].mean() and w[..., 2].mean() < img[..., 2].mean()
    assert np.array_equal(w[..., 1], img[..., 1])
    c = lighting.apply_lighting(img, temp=1 / 1.15)
    assert c[..., 0].mean() < img[..., 0].mean() and c[..., 2].mean() > img[..., 2].mean()


def test_output_type_and_presets():
    img = np.random.default_rng(1).integers(0, 256, (12, 10, 3), dtype=np.uint8)
    for kw in lighting.PRESETS.values():
        out = lighting.apply_lighting(img, **kw)
        assert out.dtype == np.uint8 and out.shape == img.shape


def test_random_lighting_is_random_but_bounded():
    img = _img()
    random.seed(0)
    outs = [lighting.random_lighting(img) for _ in range(20)]
    assert len({o.tobytes() for o in outs}) > 5
    assert all(o.dtype == np.uint8 and o.shape == img.shape for o in outs)
    assert np.array_equal(lighting.random_lighting(img, strength=0.0), img)
