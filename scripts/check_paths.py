"""Check that image paths in the annotation CSV exist under an image root; suggest fixes if not.

    python scripts/check_paths.py --csv updated_annotations.csv --image-root data/images
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--path-column", default="paths")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    paths = df[a.path_column].sample(min(a.n, len(df)), random_state=0).tolist()
    found = [os.path.exists(os.path.join(a.image_root, p)) for p in paths]
    print(f"{sum(found)}/{len(paths)} sampled paths exist under {a.image_root}")
    print("example csv paths:", paths[:3])
    if sum(found) == 0:
        print("None found. Top levels under image-root:", sorted(os.listdir(a.image_root))[:15] if os.path.isdir(a.image_root) else "(not a directory)")
        base = [os.path.basename(p) for p in paths[:50]]
        hits = {}
        for dp, _, fs in os.walk(a.image_root):
            for f in fs:
                if f in base:
                    hits[f] = os.path.join(dp, f)
            if len(hits) >= 3:
                break
        for f, p in list(hits.items())[:3]:
            print("same file name found at:", p)
        print("-> set data.image_root to the folder that makes csv paths resolve, or change data.path_column.")
    missing = [p for p, ok in zip(paths, found) if not ok]
    if missing and sum(found):
        print("some missing, e.g.:", missing[:5])


if __name__ == "__main__":
    main()
