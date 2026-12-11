"""Create identity-level (IND) and image-level (STD) splits from the STW annotation CSV.

    python scripts/make_splits.py --annotations data/splits/updated_annotations.csv --out data/splits_ours

Writes <out>/ind/*.csv and <out>/std/*.csv and prints class/identity counts so you can compare them
with the paper (42,313 images / 3,564 individuals) before training.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stw import splits as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", default="data/splits_ours")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-custom-in-train", action="store_true", help="do NOT hold the 10-per-class custom test set out")
    a = ap.parse_args()

    df = S.load_annotations(a.annotations)
    print(f"{len(df)} images, {df.new_tokens.nunique()} identities (paper: 42,313 / 3,564)")
    print("images per MST class     :", S.class_counts(df, "image").tolist())
    print("identities per MST class :", S.class_counts(df, "id").tolist())

    ind = S.make_individual_splits(df, seed=a.seed, exclude_custom_test=not a.keep_custom_in_train)
    std = S.make_image_splits(df, seed=a.seed, exclude_custom_test=not a.keep_custom_in_train)
    # hard guarantees for the IND protocol
    S.assert_identity_disjoint(ind["train"], ind["test"], "ind/train", "ind/test")
    S.assert_identity_disjoint(ind["holdout_train"], ind["holdout_val"], "ind/holdout_train", "ind/holdout_val")
    S.assert_identity_disjoint(ind["holdout_val"], ind["test"], "ind/holdout_val", "ind/test")
    if "custom_test" in ind:
        S.assert_identity_disjoint(ind["train"], ind["custom_test"], "ind/train", "custom_test")
        S.assert_identity_disjoint(ind["test"], ind["custom_test"], "ind/test", "custom_test")

    for proto, parts in (("ind", ind), ("std", std)):
        d = os.path.join(a.out, proto)
        os.makedirs(d, exist_ok=True)
        for name, part in parts.items():
            part.to_csv(os.path.join(d, f"{name}.csv"), index=False)
        print(f"[{proto}] " + ", ".join(f"{k}={len(v)}" for k, v in parts.items() if not k.startswith("cv_")))
    print(f"Wrote splits to {a.out}")


if __name__ == "__main__":
    main()
