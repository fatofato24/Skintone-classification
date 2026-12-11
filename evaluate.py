"""Evaluate a saved checkpoint on one or more CSVs (image paths relative to --image-root).

    python evaluate.py --ckpt runs/vit_small_baseline_seed42/best.pt \
        --csv data/splits/ind/test.csv --image-root data/images/full --out preds_test.csv
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
import torch

from stw import splits as S
from stw.augment import build_eval_transform
from stw.data import STWDataset, make_loader
from stw.engine import evaluate, predictions_frame
from stw.model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--path-column", default="paths")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="optional per-image predictions CSV")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device)
    m = ck["cfg"]["model"]
    model = build_model(m["arch"], False, 10, "full").to(device)
    model.load_state_dict(ck["model"])
    df = pd.read_csv(a.csv, dtype={"new_tokens": str}) if "new_tokens" in pd.read_csv(a.csv, nrows=1).columns else pd.read_csv(a.csv)
    if "new_tokens" not in df.columns:
        df["new_tokens"] = df[a.path_column]   # external sets without identity info
    loader = make_loader(STWDataset(df, a.image_root, build_eval_transform(m["img_size"], ck["mean"], ck["std"]), a.path_column),
                         a.batch_size, False, a.workers)
    sm, y, p, probs = evaluate(model, loader, device)
    print(json.dumps({k: v for k, v in sm.items() if k not in ("confusion_matrix", "per_class_recall", "per_class_ooacc")}, indent=2))
    if a.out:
        predictions_frame(df, y, p, probs).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
