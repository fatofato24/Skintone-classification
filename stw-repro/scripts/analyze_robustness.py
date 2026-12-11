"""Lighting-robustness evaluation of a trained run (needs torch; run on Colab with the GPU).

    python scripts/analyze_robustness.py --run-dir /content/drive/MyDrive/stw_runs/A/v0_baseline_seed42

For the chosen split (default: test) it measures
  1. clean performance (balanced acc, off-by-one acc, MAE) and calibration (ECE)
  2. lighting sensitivity: re-predict every image after fixed lighting changes (dark, bright, gamma, warm, cool) and report how
     many predictions flip and how far (in MST levels) they move; also performance under each change
  3. identity consistency: spread of predictions across different photos of the same person (real lighting/pose/camera variation)
Writes <run-dir>/robustness.json. Lower is better for flip rate, shift, identity spread and ECE.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stw import lighting, metrics, robustness  # noqa: E402
from stw import splits as S  # noqa: E402
from stw.augment import build_eval_transform  # noqa: E402
from stw.data import STWDataset, make_loader  # noqa: E402
from stw.engine import predict  # noqa: E402
from stw.model import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--image-root", default=None, help="override the image root stored in the run's config")
    ap.add_argument("--splits-dir", default=None, help="override the splits folder stored in the run's config")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-images", type=int, default=0, help="debug: use only the first N rows")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(a.run_dir, "best.pt"), map_location=device, weights_only=False)
    cfg, mean, std = ckpt["cfg"], ckpt["mean"], ckpt["std"]
    d, m = cfg["data"], cfg["model"]
    image_root = a.image_root or d["image_root"]
    splits_dir = a.splits_dir or d["splits_dir"]
    df = S.load_annotations(os.path.join(splits_dir, f"{a.split}.csv"))
    if a.max_images:
        df = df.iloc[: a.max_images].reset_index(drop=True)

    model = build_model(m["arch"], False, 10, "full", drop_path=m.get("drop_path", 0.0)).to(device)
    model.load_state_dict(ckpt["model"])
    ev_tf = build_eval_transform(m["img_size"], mean, std)

    def run(pre):
        ds = STWDataset(df, image_root, ev_tf, d["path_column"], pre_transform=pre)
        y, p, probs, _ = predict(model, make_loader(ds, a.batch_size, False, a.num_workers), device)
        return y, p, probs

    y, p_clean, probs_clean = run(None)
    clean = metrics.summarize(y, p_clean, 10)
    out = {"run": os.path.basename(os.path.normpath(a.run_dir)), "split": a.split, "n": int(len(y)),
           "clean": {k: float(clean[k]) for k in ("acc", "ooacc", "bacc", "wooacc", "wooacc_macro", "mae")},
           "ece": robustness.expected_calibration_error(probs_clean, y),
           "identity_argmax": robustness.identity_consistency(df["new_tokens"], p_clean),
           "identity_expected": robustness.identity_consistency(df["new_tokens"], robustness.expected_class(probs_clean)),
           "lighting": {}}
    for name, kw in lighting.PRESETS.items():
        _, p, _ = run(functools.partial(lighting.apply_lighting, **kw))
        s = robustness.prediction_shift(p_clean, p)
        pm = metrics.summarize(y, p, 10)
        s.update(bacc=float(pm["bacc"]), mae=float(pm["mae"]), ooacc=float(pm["ooacc"]))
        out["lighting"][name] = s
    out["lighting_mean"] = {k: float(np.mean([v[k] for v in out["lighting"].values()]))
                            for k in ("flip_rate", "mean_abs_shift", "bacc", "mae")}
    json.dump(out, open(os.path.join(a.run_dir, "robustness.json"), "w"), indent=2)

    print(f"[{out['run']}] n={out['n']}  bAcc {out['clean']['bacc']:.3f}  OOAcc {out['clean']['ooacc']:.3f}  MAE {out['clean']['mae']:.3f}  ECE {out['ece']:.3f}")
    print(f"  identity spread (argmax): std {out['identity_argmax']['mean_std']:.3f}, abs-dev {out['identity_argmax']['mean_abs_dev']:.3f} over {out['identity_argmax']['n_ids']} people")
    for k, v in out["lighting"].items():
        print(f"  {k:10s} flip {v['flip_rate']:.3f}  |shift| {v['mean_abs_shift']:.3f}  signed {v['mean_signed_shift']:+.3f}  bAcc {v['bacc']:.3f}")
    print(f"  mean over lighting changes: flip {out['lighting_mean']['flip_rate']:.3f}, |shift| {out['lighting_mean']['mean_abs_shift']:.3f}")


if __name__ == "__main__":
    main()
