"""Illumination changes on uint8 RGB images (numpy / OpenCV only).

Used in two places:
  * training  : `random_lighting` makes the second view for the consistency loss (variants V3 / V4)
  * evaluation: `PRESETS` are fixed, repeatable lighting changes for the sensitivity test
Model: out = clip( (x/255)^gamma * gain * channel_gain ) * 255 with channel_gain = (temp, 1, 1/temp) for (R, G, B).
temp > 1 = warmer (more red, less blue), temp < 1 = cooler. These are SYNTHETIC lighting changes: they imitate exposure
and colour-temperature shifts, not real shadows or coloured light sources (state this as a limitation).
"""
from __future__ import annotations

import random

import cv2
import numpy as np

PRESETS = {
    "dark": dict(gain=0.6),
    "bright": dict(gain=1.4),
    "low_gamma": dict(gamma=0.7),
    "high_gamma": dict(gamma=1.5),
    "warm": dict(temp=1.15),
    "cool": dict(temp=1 / 1.15),
}


def apply_lighting(img: np.ndarray, gain: float = 1.0, gamma: float = 1.0, temp: float = 1.0) -> np.ndarray:
    """img: HxWx3 uint8 RGB -> uint8 RGB."""
    x = np.arange(256, dtype=np.float32) / 255.0
    base = np.power(x, gamma) * gain
    lut = np.stack([base * temp, base, base / temp], axis=1)          # (256, 3) in R, G, B order
    lut = np.clip(lut * 255.0 + 0.5, 0, 255).astype(np.uint8).reshape(256, 1, 3)
    return cv2.LUT(np.ascontiguousarray(img), lut)


def random_lighting(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Random exposure (+-40 %), gamma (about +-30 %) and colour temperature (about +-14 %), scaled by `strength`.

    Uses the `random` module so every DataLoader worker draws different values (PyTorch seeds it per worker).
    """
    gain = 1.0 + random.uniform(-0.4, 0.4) * strength
    gamma = float(np.exp(random.uniform(-0.35, 0.35) * strength))
    temp = float(np.exp(random.uniform(-0.14, 0.14) * strength))
    return apply_lighting(img, gain=gain, gamma=gamma, temp=temp)
