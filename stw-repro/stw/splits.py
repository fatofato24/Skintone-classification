"""Identity-level (IND) and image-level (STD) splits for STW.

Follows the protocol in the paper (80/20 train/test, train further split 80/20 into
train/validation, 5-fold CV on the training individuals) and the logic of the upstream
scripts data/splits/{individual,images}_train_test_splits.py.

Annotation CSV columns (upstream `updated_annotations.csv`):
    paths, tokens, new_tokens, class (1..10), dataset, number_of_photos
`new_tokens` is the identity id; all images of one identity share one MST label.

ASSUMPTIONS (not stated in the paper, flagged in README):
  * The 10-individuals-per-class "custom test" set is built like upstream (the individuals with the
    fewest photos per class) and, by default, EXCLUDED from train/val/test so it stays held out.
  * Seed 42 as upstream.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

REQUIRED = ["paths", "new_tokens", "class"]


def load_annotations(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype={"tokens": str, "new_tokens": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns {missing}; found {list(df.columns)}")
    if not df["class"].between(1, 10).all():
        raise ValueError("`class` must be an MST level in 1..10")
    per_id = df.groupby("new_tokens")["class"].nunique()
    bad = per_id[per_id > 1]
    if len(bad):
        raise ValueError(f"{len(bad)} identities have more than one label, e.g. {list(bad.index[:5])}")
    return df.reset_index(drop=True)


def custom_test_individuals(df: pd.DataFrame, per_class: int = 10) -> list[str]:
    """Upstream rule: for each class, take the `per_class` individuals with the fewest photos."""
    if "number_of_photos" in df.columns:
        ids = df.drop_duplicates("new_tokens")[["new_tokens", "class", "number_of_photos"]]
    else:
        ids = df.groupby("new_tokens").agg(**{"class": ("class", "first"), "number_of_photos": ("paths", "size")}).reset_index()
    chosen: list[str] = []
    for label in range(1, 11):
        sub = ids[ids["class"] == label].sort_values(["number_of_photos", "new_tokens"])
        chosen += list(sub["new_tokens"].iloc[:per_class])
    return chosen


def _id_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates("new_tokens")[["new_tokens", "class"]].reset_index(drop=True)


def _stratified_split(table: pd.DataFrame, test_size: float, seed: int, label: str = "class"):
    """train_test_split, stratified when every class has >= 2 members (else warn and split randomly)."""
    counts = table[label].value_counts()
    strat = table[label] if counts.min() >= 2 else None
    if strat is None:
        print(f"WARNING: class(es) {sorted(counts[counts < 2].index.tolist())} have <2 members; this split is not stratified")
    return train_test_split(table, test_size=test_size, random_state=seed, stratify=strat)


def _kfold(table: pd.DataFrame, n_folds: int, seed: int):
    counts = table["class"].value_counts()
    k = int(min(n_folds, counts.min()))
    if k < n_folds:
        print(f"WARNING: smallest class has {counts.min()} identities; using {max(k, 2)} folds (stratified={k >= 2})")
    if k >= 2:
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(table["new_tokens"], table["class"])
    from sklearn.model_selection import KFold
    return KFold(n_splits=2, shuffle=True, random_state=seed).split(table["new_tokens"])


def make_individual_splits(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2,
                           val_size: float = 0.2, n_folds: int = 5,
                           exclude_custom_test: bool = True, custom_per_class: int = 10) -> dict[str, pd.DataFrame]:
    """IND protocol: every identity lands in exactly one partition. Returns name -> DataFrame."""
    out: dict[str, pd.DataFrame] = {}
    work = df
    if exclude_custom_test:
        custom_ids = set(custom_test_individuals(df, custom_per_class))
        out["custom_test"] = df[df["new_tokens"].isin(custom_ids)].reset_index(drop=True)
        work = df[~df["new_tokens"].isin(custom_ids)].reset_index(drop=True)

    ids = _id_table(work)
    tr_ids, te_ids = _stratified_split(ids, test_size, seed)
    out["train"] = work[work["new_tokens"].isin(tr_ids["new_tokens"])].reset_index(drop=True)
    out["test"] = work[work["new_tokens"].isin(te_ids["new_tokens"])].reset_index(drop=True)

    # hyper-parameter holdout: split the training identities again
    htr, hva = _stratified_split(tr_ids, val_size, seed)
    out["holdout_train"] = work[work["new_tokens"].isin(htr["new_tokens"])].reset_index(drop=True)
    out["holdout_val"] = work[work["new_tokens"].isin(hva["new_tokens"])].reset_index(drop=True)

    # 5-fold CV over training identities
    for k, (a, b) in enumerate(_kfold(tr_ids, n_folds, seed), start=1):
        out[f"cv_train_fold{k}"] = work[work["new_tokens"].isin(tr_ids["new_tokens"].iloc[a])].reset_index(drop=True)
        out[f"cv_val_fold{k}"] = work[work["new_tokens"].isin(tr_ids["new_tokens"].iloc[b])].reset_index(drop=True)
    return out


def make_image_splits(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2, val_size: float = 0.2,
                      exclude_custom_test: bool = True, custom_per_class: int = 10) -> dict[str, pd.DataFrame]:
    """STD protocol (diagnostic only): images split at random, identities may leak."""
    out: dict[str, pd.DataFrame] = {}
    work = df
    if exclude_custom_test:
        custom_ids = set(custom_test_individuals(df, custom_per_class))
        out["custom_test"] = df[df["new_tokens"].isin(custom_ids)].reset_index(drop=True)
        work = df[~df["new_tokens"].isin(custom_ids)].reset_index(drop=True)
    tr, te = _stratified_split(work, test_size, seed)
    out["train"], out["test"] = tr.reset_index(drop=True), te.reset_index(drop=True)
    htr, hva = _stratified_split(tr, val_size, seed)
    out["holdout_train"], out["holdout_val"] = htr.reset_index(drop=True), hva.reset_index(drop=True)
    return out


def assert_identity_disjoint(a: pd.DataFrame, b: pd.DataFrame, name_a: str = "a", name_b: str = "b") -> None:
    overlap = set(a["new_tokens"]) & set(b["new_tokens"])
    if overlap:
        raise AssertionError(f"{len(overlap)} identities appear in both {name_a} and {name_b}, e.g. {sorted(overlap)[:3]}")


def class_counts(df: pd.DataFrame, level: str = "image") -> np.ndarray:
    """Counts per MST class (index 0..9) at image or identity level."""
    d = df if level == "image" else _id_table(df)
    return np.bincount(d["class"].astype(int) - 1, minlength=10)
