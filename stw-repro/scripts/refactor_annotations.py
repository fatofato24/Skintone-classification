"""Turn the authors' all_annotated_data.csv into updated_annotations.csv.

Same logic as upstream data/splits/refactor_annotations.py (https://github.com/rikunz/STW), copied here so
no `git clone` is needed:
  * CASIA Face Africa: identities are made unique per camera folder (C1 / C2).
  * CelebA: image extensions fixed (.png / _png -> .jpg).

    python scripts/refactor_annotations.py --inp all_annotated_data.csv --out updated_annotations.csv
"""
import argparse

import pandas as pd


def refactor(df: pd.DataFrame, merge_cfa_cameras: bool = False) -> pd.DataFrame:
    """merge_cfa_cameras=True keeps ONE identity per CASIA Face-Africa token (C1 and C2 merged)."""
    df = df.copy()
    if "new_tokens" not in df.columns:
        df["new_tokens"] = df["tokens"].astype(str)
    df["new_tokens"] = df["new_tokens"].astype(str)
    cfa = df["dataset"] == "Casia Face Africa"
    for cam in ("C2", "C1"):
        m = cfa & df["paths"].str.contains(cam)
        tag = "_" if merge_cfa_cameras else f"_{cam}_"
        df.loc[m, "new_tokens"] = df.loc[m, "tokens"].astype(str) + tag + df.loc[m, "dataset"]
    celeba = df["dataset"] == "CelebA"
    m = celeba & df["paths"].str.contains("png")
    df.loc[m, "paths"] = df.loc[m, "paths"].str.replace(".png", ".jpg", regex=False)
    m = celeba & df["paths"].str.contains("_png")
    df.loc[m, "paths"] = df.loc[m, "paths"].str.replace("_png", "", regex=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", default="updated_annotations.csv")
    ap.add_argument("--merge-cfa-cameras", action="store_true")
    a = ap.parse_args()
    out = refactor(pd.read_csv(a.inp, dtype={"tokens": str, "new_tokens": str}), a.merge_cfa_cameras)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} rows, {out.new_tokens.nunique()} identities -> {a.out}")
