"""Collect finished runs into one table: mean +- std over seeds per variant, plus paired differences to the baseline.

    python scripts/aggregate_results.py --runs-root /content/drive/MyDrive/stw_runs --out results/summary

Looks for <runs-root>/**/<variant>_seed<k>/results.json (+ robustness.json if analyze_robustness.py was run).
Writes <out>.csv (per run) and <out>.md (per variant). numpy/pandas only: run it anywhere.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stw import evalstats as ES  # noqa: E402

BASELINE = "v0_baseline"
COLS = [  # (column, label, lower_is_better)
    ("bacc", "bAcc", False), ("wooacc", "wOOAcc", False), ("ooacc", "OOAcc", False), ("acc", "Acc", False), ("mae", "MAE", True),
    ("light_flip", "light flip", True), ("light_shift", "light |shift|", True),
    ("id_std", "id std", True), ("ece", "ECE", True),
]


def collect(runs_root: str) -> pd.DataFrame:
    rows = []
    for dp, _, fs in os.walk(runs_root):
        if "results.json" not in fs:
            continue
        name = os.path.basename(dp)
        m = re.match(r"^(.*)_seed(\d+)$", name)
        if not m:
            continue
        res = json.load(open(os.path.join(dp, "results.json")))
        t = res["splits"].get("test")
        if t is None:
            continue
        row = {"variant": m.group(1), "seed": int(m.group(2)), "run_dir": dp, "best_epoch": res.get("best_epoch"),
               **{k: float(t[k]) for k in ("bacc", "wooacc", "ooacc", "acc", "mae")}}
        rp = os.path.join(dp, "robustness.json")
        if os.path.exists(rp):
            r = json.load(open(rp))
            row.update(light_flip=r["lighting_mean"]["flip_rate"], light_shift=r["lighting_mean"]["mean_abs_shift"],
                       id_std=r["identity_argmax"]["mean_std"], ece=r["ece"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["variant", "seed"]).reset_index(drop=True) if rows else pd.DataFrame()


def fmt(x: pd.Series) -> str:
    x = x.dropna()
    if x.empty:
        return "-"
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.iloc[0]:.3f}"


def summarize(df: pd.DataFrame) -> str:
    cols = [c for c in COLS if c[0] in df.columns]
    lines = ["| variant | seeds | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for v, g in df.groupby("variant"):
        lines.append(f"| {v} | {len(g)} | " + " | ".join(fmt(g[c[0]]) for c in cols) + " |")
    if BASELINE in set(df["variant"]):
        base = df[df["variant"] == BASELINE].set_index("seed")
        lines += ["", f"Paired difference to `{BASELINE}` (same seed; negative = lower; 'better' depends on the metric):", "",
                  "| variant | pairs | " + " | ".join("Δ " + c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
        for v, g in df[df["variant"] != BASELINE].groupby("variant"):
            g = g.set_index("seed")
            common = g.index.intersection(base.index)
            if len(common) == 0:
                continue
            cells = []
            for c, _, _ in cols:
                if c in g.columns and c in base.columns:
                    cells.append(fmt((g.loc[common, c] - base.loc[common, c])))
                else:
                    cells.append("-")
            lines.append(f"| {v} | {len(common)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", default="results/summary")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap samples of test people (0 = skip groups/intervals)")
    ap.add_argument("--baseline", default=BASELINE)
    a = ap.parse_args()
    df = collect(a.runs_root)
    if df.empty:
        raise SystemExit(f"no finished runs (results.json in <variant>_seed<k> folders) under {a.runs_root}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.drop(columns=["run_dir"]).to_csv(a.out + ".csv", index=False)
    md = summarize(df)
    open(a.out + ".md", "w").write(md + "\n")
    print(md)
    print(f"\n-> {a.out}.csv / {a.out}.md")
    if a.bootstrap > 0:
        tables = {}
        for _, row in df.iterrows():
            pp = os.path.join(row["run_dir"], "preds_test.csv")
            if os.path.exists(pp):
                tables.setdefault(row["variant"], []).append(ES.person_tables(pd.read_csv(pp)))
        if tables:
            res = ES.bootstrap(tables, a.bootstrap)
            rep = ES.report_markdown(res, a.baseline)
            open(a.out + "_groups.md", "w").write(rep)
            print("\n" + rep)
            print(f"-> {a.out}_groups.md")


if __name__ == "__main__":
    main()
