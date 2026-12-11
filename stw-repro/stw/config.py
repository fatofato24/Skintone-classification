"""YAML config loading with a simple `base:` inheritance, so each variant file only lists what it changes.

    base: base_colab.yaml      # resolved relative to the variant file
    train: {loss: soft_ordinal}
"""
from __future__ import annotations

import os

import yaml


def deep_update(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        base_path = base if os.path.isabs(base) else os.path.join(os.path.dirname(os.path.abspath(path)), base)
        cfg = deep_update(load_config(base_path), cfg)
    return cfg
