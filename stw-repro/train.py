"""Train the SkinToneNet baseline (ViT-S/16, full-image input) and evaluate it.

    python train.py --config configs/vit_small_baseline.yaml

Model selection uses only the validation split (holdout_val). The test split is touched once, at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
import yaml

from stw import splits as S
from stw.config import load_config
from stw.augment import build_eval_transform, build_train_transform
from stw.data import STWDataset, compute_channel_stats, make_loader
from stw.engine import evaluate, predictions_frame, seed_everything, train_one_epoch
from stw.losses import build_loss
from stw.model import build_model


def load_split(cfg, name):
    path = os.path.join(cfg["data"]["splits_dir"], f"{name}.csv")
    return S.load_annotations(path) if os.path.exists(path) else None


def make_optimizer(cfg, model):
    params = [p for p in model.parameters() if p.requires_grad]
    o = cfg["train"]
    if o["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=o["lr"], weight_decay=o["weight_decay"])
    if o["optimizer"] == "adam":
        return torch.optim.Adam(params, lr=o["lr"], weight_decay=o["weight_decay"])
    if o["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=o["lr"], momentum=0.9, weight_decay=o["weight_decay"], nesterov=True)
    raise ValueError(o["optimizer"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None, help="override output_dir (e.g. one folder per team member)")
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs (smoke tests)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.out:
        cfg["output_dir"] = args.out
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run = args.run_name or f"{cfg['name']}_seed{cfg['seed']}"
    run_dir = os.path.join(cfg["output_dir"], run)
    os.makedirs(run_dir, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(run_dir, "config.yaml"), "w"))   # the MERGED config actually used

    d = cfg["data"]
    train_df, val_df = load_split(cfg, d["train_split"]), load_split(cfg, d["val_split"])
    if train_df is None or val_df is None:
        raise SystemExit(f"Missing split CSVs in {d['splits_dir']}. Run scripts/make_splits.py first.")
    S.assert_identity_disjoint(train_df, val_df, "train", "val")  # IND protocol sanity check
    print(f"train: {len(train_df)} imgs / {train_df.new_tokens.nunique()} ids | val: {len(val_df)} imgs / {val_df.new_tokens.nunique()} ids")

    stats_path = os.path.join(run_dir, "channel_stats.json")
    if os.path.exists(stats_path):
        mean, std = json.load(open(stats_path))
    else:
        mean, std = compute_channel_stats(train_df, d["image_root"], d["path_column"])
        json.dump([mean, std], open(stats_path, "w"))

    size = cfg["model"]["img_size"]
    cw = float(cfg["train"].get("consistency_weight", 0.0))
    tr_ds = STWDataset(train_df, d["image_root"], build_train_transform(size, mean, std, cfg.get("augment")), d["path_column"],
                       two_views=cw > 0, light_strength=float(cfg["train"].get("light_strength", 1.0)))
    ev_tf = build_eval_transform(size, mean, std)
    bs, nw = cfg["train"]["batch_size"], cfg["train"]["num_workers"]
    tr_loader = make_loader(tr_ds, bs, True, nw)
    val_loader = make_loader(STWDataset(val_df, d["image_root"], ev_tf, d["path_column"]), bs, False, nw)

    m = cfg["model"]
    model = build_model(m["arch"], m["pretrained"], 10, m["finetune"], m.get("unfreeze_last_blocks", 2), m.get("drop_path", 0.0)).to(device)
    counts = np.bincount(tr_ds.labels, minlength=10)
    criterion = build_loss(cfg["train"]["loss"], counts, 10, cfg["train"].get("ordinal_mode", "argmax"), float(cfg["train"].get("soft_sigma", 1.0))).to(device)
    optimizer = make_optimizer(cfg, model)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=cfg["train"]["lr_factor"], patience=cfg["train"]["lr_patience"])
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and cfg["train"]["amp"]) else None

    best, best_ep, bad, history = -1.0, -1, 0, []
    ckpt = os.path.join(run_dir, "best.pt")
    for ep in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        loss = train_one_epoch(model, tr_loader, criterion, optimizer, device, scaler, cfg["train"].get("grad_clip", 1.0), cw)
        vm, *_ = evaluate(model, val_loader, device)
        score = vm[cfg["train"]["select_metric"]]
        sched.step(score)
        history.append({"epoch": ep, "train_loss": loss, "val_bacc": vm["bacc"], "val_wooacc": vm["wooacc"], "val_acc": vm["acc"], "val_mae": vm["mae"],
                        "lr": optimizer.param_groups[0]["lr"], "sec": time.time() - t0})
        print(f"ep {ep:03d} loss {loss:.4f} | val bAcc {vm['bacc']:.3f} wOOAcc {vm['wooacc']:.3f} acc {vm['acc']:.3f} | lr {optimizer.param_groups[0]['lr']:.2e}")
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)
        if score > best:
            best, best_ep, bad = score, ep, 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "mean": mean, "std": std, "epoch": ep, "val": vm}, ckpt)
        else:
            bad += 1
            if bad >= cfg["train"]["early_stop_patience"]:
                print(f"early stop at epoch {ep} (best {best_ep})")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    results = {"run": run, "seed": cfg["seed"], "best_epoch": best_ep, "select_metric": cfg["train"]["select_metric"], "splits": {}}
    eval_sets = [("val", val_df, d["image_root"]), ("test", load_split(cfg, d["test_split"]), d["image_root"]),
                 ("custom_test", load_split(cfg, "custom_test"), d["image_root"])]
    for ext in cfg.get("external", []) or []:   # MSTE / CCv2 / FACET if you have licensed access
        eval_sets.append((ext["name"], S.load_annotations(ext["csv"]) if "new_tokens" in pd.read_csv(ext["csv"], nrows=1).columns
                          else pd.read_csv(ext["csv"]).assign(new_tokens=lambda x: x["paths"]), ext["image_root"]))
    for name, df, root in eval_sets:
        if df is None:
            continue
        loader = make_loader(STWDataset(df, root, ev_tf, d["path_column"]), bs, False, nw)
        sm, y, p, probs = evaluate(model, loader, device)
        results["splits"][name] = sm
        predictions_frame(df, y, p, probs).to_csv(os.path.join(run_dir, f"preds_{name}.csv"), index=False)
        print(f"[{name}] n={sm['n']} bAcc {sm['bacc']:.3f} wOOAcc {sm['wooacc']:.3f} Acc {sm['acc']:.3f} OOAcc {sm['ooacc']:.3f}")
    json.dump(results, open(os.path.join(run_dir, "results.json"), "w"), indent=2)
    print(f"Saved results to {run_dir}")


if __name__ == "__main__":
    main()
