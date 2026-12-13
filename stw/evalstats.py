"""Group metrics and person-level bootstrap confidence intervals from saved test predictions (numpy/pandas only).

Why: the test set has only 376 people and the dark classes have 1-3 people each, so a single accuracy number hides a lot of
noise. We resample PEOPLE (not images, because photos of one person are not independent) and report 95 % intervals.
These intervals cover test-set sampling noise only; training-seed variation is reported separately as mean +- std over seeds.

Input: the `preds_test.csv` written by train.py (columns paths, new_tokens, y_true, y_pred in MST 1..10, p1..p10).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 10
GROUPS = {"light": (0, 3), "medium": (3, 6), "dark": (6, 10)}      # MST 1-3, 4-6, 7-10 (0-indexed slices)
METRICS = ["acc", "ooacc", "bacc", "bacc_1_7", "mae", "acc_light", "acc_medium", "acc_dark", "id_std"] + [f"recall_{c}" for c in range(1, 7)]
LOWER_IS_BETTER = {"mae", "id_std"}


def person_tables(preds: pd.DataFrame) -> dict:
    """Per-person counts: N (images per true class), C (exact hits), O (off-by-one hits), abs error, spread of predictions."""
    y = preds["y_true"].to_numpy(int) - 1
    p = preds["y_pred"].to_numpy(int) - 1
    ids, inv = np.unique(preds["new_tokens"].astype(str).to_numpy(), return_inverse=True)
    P = len(ids)
    N, C, O = np.zeros((P, K)), np.zeros((P, K)), np.zeros((P, K))
    np.add.at(N, (inv, y), 1)
    np.add.at(C, (inv, y), (y == p).astype(float))
    np.add.at(O, (inv, y), (np.abs(y - p) <= 1).astype(float))
    n = np.bincount(inv, minlength=P).astype(float)
    E = np.bincount(inv, weights=np.abs(y - p).astype(float), minlength=P)
    mean = np.bincount(inv, weights=p.astype(float), minlength=P) / n
    S = np.sqrt(np.bincount(inv, weights=(p - mean[inv]) ** 2, minlength=P) / n)
    return {"ids": ids, "N": N, "C": C, "O": O, "E": E, "n": n, "S": S, "valid": (n >= 2).astype(float)}


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def metrics_from_weights(t: dict, W) -> dict:
    """Metrics for one weight vector per row of W (row = one bootstrap sample of people; all ones = the real test set)."""
    W = np.atleast_2d(np.asarray(W, float))
    Nt, Ct, Ot = W @ t["N"], W @ t["C"], W @ t["O"]
    rec = _div(Ct, Nt)
    out = {"acc": _div(Ct.sum(1), Nt.sum(1)), "ooacc": _div(Ot.sum(1), Nt.sum(1)),
           "mae": _div(W @ t["E"], W @ t["n"])}
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["bacc"] = np.nanmean(rec, axis=1)
            out["bacc_1_7"] = np.nanmean(rec[:, :7], axis=1)
    for g, (a, b) in GROUPS.items():
        out[f"acc_{g}"] = _div(Ct[:, a:b].sum(1), Nt[:, a:b].sum(1))
    wv = W * t["valid"]
    out["id_std"] = _div(wv @ np.nan_to_num(t["S"]), wv.sum(1))
    for c in range(6):
        out[f"recall_{c + 1}"] = rec[:, c]
    return out


def bootstrap(tables: dict[str, list[dict]], n_boot: int = 2000, seed: int = 0) -> dict:
    """tables: variant -> list of person_tables (one per seed). Same resampled people for every variant and seed.

    Returns variant -> {"point": {metric: value}, "boot": {metric: array(n_boot)}}, each averaged over the seeds of the variant.
    """
    first = next(iter(tables.values()))[0]
    P = len(first["ids"])
    for tabs in tables.values():
        for t in tabs:
            if not np.array_equal(t["ids"], first["ids"]):
                raise ValueError("runs were evaluated on different test people; they must share the same frozen split")
    W = np.random.default_rng(seed).multinomial(P, np.full(P, 1.0 / P), size=n_boot).astype(float)
    ones = np.ones((1, P))
    res = {}
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    for v, tabs in tables.items():
        boot = [metrics_from_weights(t, W) for t in tabs]
        point = [metrics_from_weights(t, ones) for t in tabs]
        res[v] = {"point": {m: float(np.nanmean([p[m][0] for p in point])) for m in METRICS},
                  "boot": {m: np.nanmean([b[m] for b in boot], axis=0) for m in METRICS}}
    return res


def _ci(x):
    x = x[~np.isnan(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (float("nan"), float("nan"))


def report_markdown(res: dict, baseline: str | None, metrics=None) -> str:
    metrics = metrics or ["acc", "ooacc", "bacc_1_7", "mae", "acc_light", "acc_medium", "acc_dark", "id_std"]
    lines = ["### Test results with 95 % intervals over test people (mean over seeds)", "",
             "| variant | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for v, r in res.items():
        cells = []
        for m in metrics:
            lo, hi = _ci(r["boot"][m])
            cells.append(f"{r['point'][m]:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    if baseline in res:
        lines += ["", f"### Difference to `{baseline}` (same people, same seeds). `*` = interval excludes 0", "",
                  "| variant | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
        for v, r in res.items():
            if v == baseline:
                continue
            cells = []
            for m in metrics:
                d = r["boot"][m] - res[baseline]["boot"][m]
                lo, hi = _ci(d)
                star = "*" if (lo > 0 or hi < 0) else ""
                cells.append(f"{r['point'][m] - res[baseline]['point'][m]:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines += ["", "acc / ooacc / mae: all test images. bacc_1_7: mean recall over MST 1-7 (classes 8-10 have 1-3 test people, too few to score).",
              "acc_light / acc_medium / acc_dark: exact accuracy within true MST 1-3 / 4-6 / 7-10 (dark = only 15 test people: indicative only).",
              "id_std: spread of predictions across photos of the same person (lower = more consistent).",
              "Intervals reflect test-set sampling only (people resampled); seed-to-seed variation is in summary.md.", ""]
    lines += ["### Per-class recall, MST 1-6 (mean over seeds)", "", "| variant | " + " | ".join(f"MST {c}" for c in range(1, 7)) + " |", "|---|" + "---|" * 6]
    for v, r in res.items():
        lines.append(f"| {v} | " + " | ".join(f"{r['point'][f'recall_{c}']:.3f}" for c in range(1, 7)) + " |")
    return "\n".join(lines) + "\n"
