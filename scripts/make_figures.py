"""Rebuild the report figures (Fig 1-6) from the saved run folders. numpy / pandas / matplotlib only, no GPU.

Expected layout: <runs-root>/<anything>/<variant>_seed<k>/{history.csv, robustness.json, preds_test.csv}
(e.g. the shared `stw_results/<A|B|C>/...` folder, or a single `stw_runs/<MEMBER>` folder).

    python scripts/make_figures.py --runs-root /content/drive/MyDrive/stw_results --out results/figures
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PRESETS = ["dark", "bright", "low_gamma", "high_gamma", "warm", "cool"]
GROUPS = {"light MST 1-3": (1, 3), "medium MST 4-6": (4, 6), "dark MST 7-10": (7, 10)}


def runs(root, variant, fname):
    return sorted(glob.glob(os.path.join(root, "*", f"{variant}_seed*", fname)))


def fig1_curves(root, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for f in runs(root, "v0_baseline", "history.csv"):
        h = pd.read_csv(f); s = f.split("seed")[-1].split(os.sep)[0]
        ax[0].plot(h.epoch, h.train_loss, marker="o", label=f"seed {s}")
        ax[1].plot(h.epoch, h.val_acc, marker="o", label=f"seed {s}")
    ax[0].set_title("V0: training loss"); ax[1].set_title("V0: validation accuracy")
    for a in ax:
        a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig1_v0_curves.png"), dpi=200); plt.close()


def fig2_3_lighting(root, out, variants=("v0_baseline", "v3_consist", "v4_both")):
    for key, label, fn in [("flip_rate", "flip rate (share of images whose class changes)", "fig2_lighting_flip.png"),
                           ("mean_signed_shift", "signed shift in classes (+ = predicted darker)", "fig3_lighting_shift.png")]:
        fig, ax = plt.subplots(figsize=(8, 4)); w = 0.25
        for i, v in enumerate(variants):
            vals = []
            for p in PRESETS:
                xs = [json.load(open(f))["lighting"][p][key] for f in runs(root, v, "robustness.json")]
                vals.append(np.mean(xs) if xs else np.nan)
            ax.bar(np.arange(6) + i * w, vals, w, label=v)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(np.arange(6) + w); ax.set_xticklabels(PRESETS); ax.set_ylabel(label); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(out, fn), dpi=200); plt.close()


def fig4_5_groups(root, out, variants=("v0_baseline", "v2_softord", "v3_consist", "v4_both")):
    fig, ax = plt.subplots(figsize=(8, 4)); w = 0.2
    for i, v in enumerate(variants):
        res = []
        for a, b in GROUPS.values():
            accs = []
            for f in runs(root, v, "preds_test.csv"):
                d = pd.read_csv(f); d = d[(d.y_true >= a) & (d.y_true <= b)]
                accs.append((d.y_true == d.y_pred).mean())
            res.append(np.mean(accs) if accs else np.nan)
        ax.bar(np.arange(3) + i * w, res, w, label=v)
    ax.set_xticks(np.arange(3) + 1.5 * w); ax.set_xticklabels(GROUPS.keys()); ax.set_ylabel("exact accuracy"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig4_groups.png"), dpi=200); plt.close()
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, v in enumerate(variants):
        rec = []
        for c in range(1, 7):
            r = []
            for f in runs(root, v, "preds_test.csv"):
                d = pd.read_csv(f); d = d[d.y_true == c]
                if len(d):
                    r.append((d.y_pred == c).mean())
            rec.append(np.mean(r) if r else np.nan)
        ax.bar(np.arange(6) + i * w, rec, w, label=v)
    ax.set_xticks(np.arange(6) + 1.5 * w); ax.set_xticklabels([f"MST {c}" for c in range(1, 7)]); ax.set_ylabel("recall"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig5_per_class_recall.png"), dpi=200); plt.close()


def reliability(root, v, bins=10):
    conf, corr = [], []
    for f in runs(root, v, "preds_test.csv"):
        d = pd.read_csv(f); P = d[[f"p{c}" for c in range(1, 11)]].to_numpy()
        conf.append(P.max(1)); corr.append((P.argmax(1) + 1 == d.y_true.to_numpy()).astype(float))
    conf, corr = np.concatenate(conf), np.concatenate(corr)
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    keep = [b for b in range(bins) if (idx == b).any()]
    return [conf[idx == b].mean() for b in keep], [corr[idx == b].mean() for b in keep], [int((idx == b).sum()) for b in keep]


def fig6_reliability(root, out, variants=("v0_baseline", "v2_softord")):
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    for v in variants:
        xs, ys, n = reliability(root, v); ax.plot(xs, ys, marker="o", label=v)
        print(v, "images per confidence bin:", n)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig6_reliability.png"), dpi=200); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig1_curves(a.runs_root, a.out); fig2_3_lighting(a.runs_root, a.out)
    fig4_5_groups(a.runs_root, a.out); fig6_reliability(a.runs_root, a.out)
    print("wrote:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
