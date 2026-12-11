import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

from stw import robustness as R
from stw.config import load_config

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import aggregate_results as AG  # noqa: E402


def test_prediction_shift():
    s = R.prediction_shift([3, 3, 3, 3], [3, 4, 2, 6])
    assert s["flip_rate"] == 0.75
    assert np.isclose(s["mean_abs_shift"], (0 + 1 + 1 + 3) / 4)
    assert np.isclose(s["mean_signed_shift"], (0 + 1 - 1 + 3) / 4)


def test_identity_consistency():
    toks = ["a", "a", "a", "b", "b", "c"]
    vals = [4, 4, 4, 2, 4, 9]              # a: identical, b: spread 1, c: single photo (ignored)
    r = R.identity_consistency(toks, vals)
    assert r["n_ids"] == 2 and r["n_images"] == 5
    assert np.isclose(r["mean_std"], (0 + 1.0) / 2)
    assert np.isclose(r["frac_identical"], 0.5)
    assert R.identity_consistency(["x"], [1])["n_ids"] == 0


def test_ece():
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    assert R.expected_calibration_error(perfect, y) == 0.0
    wrong_conf = np.eye(3)[[1, 2, 0, 1]]           # confident and always wrong
    assert np.isclose(R.expected_calibration_error(wrong_conf, y), 1.0)


def test_expected_class():
    p = np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5]])
    assert np.allclose(R.expected_class(p), [1.0, 1.0])


def test_config_inheritance(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"name": "b", "train": {"loss": "ce", "lr": 1, "epochs": 3}, "augment": {"hue_sat": 0.3}}))
    (tmp_path / "v.yaml").write_text(yaml.safe_dump({"base": "base.yaml", "name": "v", "train": {"loss": "soft_ordinal"}}))
    c = load_config(str(tmp_path / "v.yaml"))
    assert c["name"] == "v" and c["train"] == {"loss": "soft_ordinal", "lr": 1, "epochs": 3} and c["augment"]["hue_sat"] == 0.3


def _fake_run(root, variant, seed, bacc, flip):
    d = root / "A" / f"{variant}_seed{seed}"; d.mkdir(parents=True)
    test = {"bacc": bacc, "wooacc": 0.8, "ooacc": 0.7, "acc": 0.4, "mae": 1.0}
    json.dump({"best_epoch": 3, "splits": {"test": test}}, open(d / "results.json", "w"))
    json.dump({"lighting_mean": {"flip_rate": flip, "mean_abs_shift": flip}, "identity_argmax": {"mean_std": 0.5}, "ece": 0.1},
              open(d / "robustness.json", "w"))


def test_aggregate(tmp_path):
    for s, (b, v) in enumerate([(0.40, 0.30), (0.42, 0.32)], start=42):
        _fake_run(tmp_path, "v0_baseline", s, b, v)
        _fake_run(tmp_path, "v3_consist", s, b + 0.01, v - 0.1)
    df = AG.collect(str(tmp_path))
    assert len(df) == 4 and set(df.variant) == {"v0_baseline", "v3_consist"}
    md = AG.summarize(df)
    assert "v3_consist" in md and "Paired difference" in md
    assert "-0.100 ± 0.000" in md                    # light flip: v3 is exactly 0.1 lower for both seeds
