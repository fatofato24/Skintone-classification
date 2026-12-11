"""End-to-end smoke test on synthetic images. Needs torch/timm/albumentations (skipped otherwise).

    pytest tests/test_torch_smoke.py -x -q

Uses randomly initialised ViT-S (no weight download) and 2 epochs, so it only checks that the
pipeline runs and writes its outputs, not that it learns anything useful.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("torch"); pytest.importorskip("timm"); pytest.importorskip("albumentations")
import cv2  # noqa: E402

from stw import splits as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_data(tmp_path):
    rng = np.random.default_rng(0)
    img_dir = tmp_path / "imgs"; img_dir.mkdir()
    rows = []
    for c in range(1, 11):
        for k in range(44):                       # >= 40 ids/class so the splits stratify cleanly
            tok = f"c{c}_id{k}"
            for j in range(2):
                base = int(240 - 22 * (c - 1))    # darker image for higher MST class
                img = np.clip(rng.normal(base, 12, (64, 64, 3)), 0, 255).astype(np.uint8)
                rel = f"{tok}_{j}.jpg"; cv2.imwrite(str(img_dir / rel), img)
                rows.append({"paths": rel, "tokens": tok, "new_tokens": tok, "class": c, "dataset": "syn", "number_of_photos": 2})
    ann = tmp_path / "ann.csv"; pd.DataFrame(rows).to_csv(ann, index=False)

    out = tmp_path / "splits"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_splits.py"), "--annotations", str(ann), "--out", str(out)], check=True)

    return img_dir, out


def _cfg(tmp_path, img_dir, out, **train_extra):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "vit_small_baseline.yaml")))
    cfg.update(output_dir=str(tmp_path / "runs"))
    cfg["data"].update(image_root=str(img_dir), splits_dir=str(out / "ind"))
    cfg["model"].update(pretrained=False)
    cfg["train"].update(epochs=2, batch_size=16, num_workers=0, amp=False, **train_extra)
    cfg_path = tmp_path / "cfg.yaml"; yaml.safe_dump(cfg, open(cfg_path, "w"))
    return cfg_path


def test_train_end_to_end(tmp_path):
    img_dir, out = _make_data(tmp_path)
    cfg_path = _cfg(tmp_path, img_dir, out)

    subprocess.run([sys.executable, os.path.join(ROOT, "train.py"), "--config", str(cfg_path), "--run-name", "smoke"], check=True, cwd=ROOT)
    res = json.load(open(tmp_path / "runs" / "smoke" / "results.json"))
    assert {"val", "test", "custom_test"} <= set(res["splits"])
    assert 0.0 <= res["splits"]["test"]["wooacc"] <= 1.0
    assert (tmp_path / "runs" / "smoke" / "best.pt").exists()


def test_consistency_variant_and_robustness(tmp_path):
    """V4-style run (soft ordinal labels + lighting-consistency loss) then the lighting-robustness evaluation."""
    img_dir, out = _make_data(tmp_path)
    cfg_path = _cfg(tmp_path, img_dir, out, loss="soft_ordinal", soft_sigma=1.0, consistency_weight=0.5)
    subprocess.run([sys.executable, os.path.join(ROOT, "train.py"), "--config", str(cfg_path), "--run-name", "v4smoke", "--epochs", "1"], check=True, cwd=ROOT)
    run_dir = tmp_path / "runs" / "v4smoke"
    assert (run_dir / "best.pt").exists()
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "analyze_robustness.py"), "--run-dir", str(run_dir),
                    "--num-workers", "0", "--batch-size", "16"], check=True, cwd=ROOT)
    r = json.load(open(run_dir / "robustness.json"))
    assert {"dark", "bright", "warm", "cool"} <= set(r["lighting"])
    assert 0.0 <= r["lighting_mean"]["flip_rate"] <= 1.0 and r["identity_argmax"]["n_ids"] > 0
