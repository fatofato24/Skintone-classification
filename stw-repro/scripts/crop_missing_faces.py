"""Create the face crops that are missing from the authors' Drive zip (CASIA Face-Africa, CASIA V5, CelebA).

Uses the SAME cropping geometry, MediaPipe detector settings, 300x300 size and file naming as the authors'
data/dataset_creation/images/full_image_dataset.py (https://github.com/vitorpmh/STW), but locates the raw images
flexibly, so the folder layout of your downloads does not have to match theirs exactly.

    python scripts/crop_missing_faces.py --annotations data/updated_annotations.csv \
        --raw-root data/OpenData --crops-root data/images/all_cropped_images_by_class

Needs `mediapipe==0.10.21` (upstream pin; they state Python <= 3.12), opencv-python, pandas, tqdm.
Resumable: crops that already exist are skipped. Raw files that cannot be found are listed in <crops-root>/../crop_log.txt.

Run `--dry-run` first: it only reports how many raw files can be located (no mediapipe needed).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import cv2 as cv
import numpy as np
import pandas as pd

DEFAULT_DATASETS = ["Casia Face Africa", "Casia V5", "CelebA"]


def build_index(raw_root: str, max_depth: int = 4) -> dict[tuple, list[str]]:
    """Map the last k path components (k=1..max_depth, lower-cased) -> full file paths."""
    index: dict[tuple, list[str]] = defaultdict(list)
    n = 0
    for dp, _, fs in os.walk(raw_root):
        rel_dir = os.path.relpath(dp, raw_root)
        parts_dir = [] if rel_dir == "." else rel_dir.replace("\\", "/").split("/")
        for f in fs:
            full = os.path.join(dp, f)
            parts = [p.lower() for p in parts_dir + [f]]
            for k in range(1, min(max_depth, len(parts)) + 1):
                index[tuple(parts[-k:])].append(full)
            n += 1
    print(f"indexed {n} files under {raw_root}")
    return index


def locate(csv_path: str, raw_root: str, index: dict, max_depth: int = 4) -> str | None:
    """Find the raw image for a CSV path: exact path first, then the longest unique path suffix."""
    direct = os.path.join(raw_root, csv_path)
    if os.path.exists(direct):
        return direct
    parts = [p.lower() for p in csv_path.replace("\\", "/").split("/")]
    for k in range(min(max_depth, len(parts)), 0, -1):
        hits = index.get(tuple(parts[-k:]), [])
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return None   # ambiguous (shorter suffixes would be even more ambiguous)
    return None


def crop_face(image: np.ndarray, rel_box, expansion: float = 0.33, standard_size: int = 300) -> np.ndarray:
    """Geometry copied from the authors' crop_faces_single_image()."""
    ih, iw, _ = image.shape
    bx, by, bw, bh = rel_box
    x, y, w, h = int(bx * iw), int(by * ih), int(bw * iw), int(bh * ih)
    if w > h:
        factor = int(w * expansion)
        y_start = max(0, (y - (w - h) - factor)); y_end = y + h
        x_start = max(0, int(x - factor / 2)); x_end = int(x + w + factor / 2)
    else:
        factor = int(h * expansion)
        y_start = max(0, int(y - factor)); y_end = y + h
        x_start = max(0, int(x - (h - w) / 2 - factor / 2)); x_end = max(0, int(x + w + (h - w) / 2 + factor / 2))
    cropped = image[y_start:y_end, x_start:x_end]
    if cropped.shape[0] != cropped.shape[1]:
        height, width, _ = cropped.shape
        square = max(height, width)
        pt = (square - height) // 2; pb = square - height - pt
        pl = (square - width) // 2; pr = square - width - pl
        cropped = cv.copyMakeBorder(cropped, pt, pb, pl, pr, borderType=cv.BORDER_REFLECT)
    return cv.resize(cropped, (standard_size, standard_size))


def make_detector():
    try:
        import mediapipe as mp
        fd = mp.solutions.face_detection
    except Exception as e:  # pragma: no cover
        sys.exit(f"mediapipe (legacy `solutions` API) not available: {e}\n"
                 "Use Python <= 3.12 and `pip install mediapipe==0.10.21` (the authors' pin).")
    det = fd.FaceDetection(min_detection_confidence=0.5)

    def detect(image_bgr):
        res = det.process(cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB))
        out = []
        for d in (res.detections or []):
            b = d.location_data.relative_bounding_box
            out.append((b.xmin, b.ymin, b.width, b.height))
        return out
    return detect


def main(argv=None, detector=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--crops-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--dry-run", action="store_true", help="only report how many raw files can be located")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.annotations, dtype={"tokens": str, "new_tokens": str})
    df = df[df["dataset"].isin(a.datasets)].reset_index(drop=True)
    print(f"{len(df)} CSV rows for {a.datasets}")
    index = build_index(a.raw_root)

    found = {}
    for i, p in enumerate(df["paths"]):
        found[i] = locate(p, a.raw_root, index)
    df["raw"] = [found[i] for i in range(len(df))]
    print("\nraw image located, per dataset:")
    print(df.assign(located=df["raw"].notna()).groupby("dataset")["located"].agg(["sum", "size"]).to_string())
    log_path = os.path.join(os.path.dirname(os.path.abspath(a.crops_root)), "crop_log.txt")
    missing = df[df["raw"].isna()]
    if len(missing):
        print(f"\n{len(missing)} CSV paths have no raw file, e.g.: {missing['paths'].head(3).tolist()}")
        print("raw-root top level:", sorted(os.listdir(a.raw_root))[:10])
    if a.dry_run:
        return

    detect = detector or make_detector()
    for c in range(1, 11):
        os.makedirs(os.path.join(a.crops_root, str(c)), exist_ok=True)
    stats = defaultdict(lambda: defaultdict(int))
    with open(log_path, "w") as log:
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = lambda x, **k: x
        for _, row in tqdm(df.iterrows(), total=len(df), ncols=90, desc="cropping"):
            ds = row["dataset"]
            if not isinstance(row["raw"], str):
                stats[ds]["no_raw"] += 1; log.write(f"NO RAW FILE: {row['paths']}\n"); continue
            out_dir = os.path.join(a.crops_root, str(int(row["class"])))
            if os.path.exists(os.path.join(out_dir, f"{row['new_tokens']}{os.path.splitext(os.path.basename(row['paths']))[0]}_face_1.jpg")):
                stats[ds]["already"] += 1; continue
            try:
                image = cv.imread(row["raw"])
                if image is None:
                    stats[ds]["unreadable"] += 1; log.write(f"UNREADABLE: {row['raw']}\n"); continue
                boxes = detect(image)
                if not boxes:
                    stats[ds]["no_face"] += 1; log.write(f"NO FACE: {row['raw']}\n"); continue
                base = os.path.splitext(os.path.basename(row["paths"]))[0]   # same stem the authors use
                for i, box in enumerate(boxes):
                    cv.imwrite(os.path.join(out_dir, f"{row['new_tokens']}{base}_face_{i + 1}.jpg"), crop_face(image, box))
                stats[ds]["written"] += 1
            except Exception as e:  # keep going, like the authors' script
                stats[ds]["error"] += 1; log.write(f"ERROR {row['raw']}: {e}\n")
    print("\nsummary:")
    for ds, s in stats.items():
        print(f"  {ds}: {dict(s)}")
    print(f"log: {log_path}")


if __name__ == "__main__":
    main()
