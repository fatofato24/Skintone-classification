"""Build an annotation CSV for the face crops that actually exist on disk.

The authors' Drive zip stores crops as  <crops_root>/<MST class>/<new_token><original file stem>_face_<n>.jpg
while updated_annotations.csv lists the ORIGINAL image paths. This script matches the two and writes a CSV
with columns paths (relative to crops_root), tokens, new_tokens, dataset, class, number_of_photos.

    python scripts/build_crop_annotations.py --annotations updated_annotations.csv \
        --crops-root data/images/all_cropped_images_by_class --out data/crop_annotations.csv

--merge-cfa-cameras : identity = tokens+dataset for CASIA Face-Africa (C1 and C2 folders with the same token become
    ONE identity). The upstream script makes them separate identities (4,667 vs the paper's 3,564 individuals); if
    they are really the same people that would leak identities across splits, so merging is the safe choice.
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--crops-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge-cfa-cameras", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv(a.annotations, dtype={"tokens": str, "new_tokens": str})
    files = {}
    for cls in sorted(os.listdir(a.crops_root)):
        d = os.path.join(a.crops_root, cls)
        if os.path.isdir(d):
            for f in os.listdir(d):
                files[f] = cls
    print(f"{len(files)} crop files on disk")

    rows, mismatched = [], 0
    for path, tok, new_tok, ds, label in zip(df["paths"], df["tokens"], df["new_tokens"], df["dataset"], df["class"]):
        stem = os.path.splitext(os.path.basename(path))[0]
        for k in (1, 2, 3, 4):
            name = f"{new_tok}{stem}_face_{k}.jpg"
            folder = files.get(name)
            if folder is None:
                continue
            if str(folder) != str(label):
                mismatched += 1
            ident = f"{tok}_{ds}" if (a.merge_cfa_cameras and ds == "Casia Face Africa") else new_tok
            rows.append({"paths": f"{folder}/{name}", "tokens": tok, "new_tokens": ident, "dataset": ds,
                         "class": int(label), "source_path": path})
    out = pd.DataFrame(rows).drop_duplicates("paths").reset_index(drop=True)
    out["number_of_photos"] = out.groupby("new_tokens")["paths"].transform("size")
    out.to_csv(a.out, index=False)

    print(f"{len(out)} crops matched ({len(files) - len(out)} crop files unmatched), {out.new_tokens.nunique()} identities")
    if mismatched:
        print(f"WARNING: {mismatched} crops sit in a class folder different from the CSV class (CSV class used)")
    print(out.groupby("dataset").agg(images=("paths", "size"), identities=("new_tokens", "nunique")).to_string())
    print("images per MST class    :", out["class"].value_counts().reindex(range(1, 11), fill_value=0).tolist())
    print("identities per MST class:", out.drop_duplicates("new_tokens")["class"].value_counts().reindex(range(1, 11), fill_value=0).tolist())
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
