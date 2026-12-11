#!/usr/bin/env bash
# One-time setup of a fresh Colab runtime. Run after mounting Drive (see notebooks/colab_run.ipynb).
#   bash scripts/colab_setup.sh
# Expects in Drive:  MyDrive/PublicSkinToneData/images.zip   (authors' crops)
#                    MyDrive/stw_shared/crop_annotations.csv and stw_shared/splits_ours/ind/*.csv   (built ONCE, shared)
set -euo pipefail
DRIVE=${DRIVE:-/content/drive/MyDrive}
SRC=${SRC:-$DRIVE/PublicSkinToneData}
SHARED=${SHARED:-$DRIVE/stw_shared}
IMG=/content/data/images/all_cropped_images_by_class

mkdir -p /content/data
if [ ! -d "$IMG" ]; then
  echo "copying + unzipping images (about 1 minute) ..."
  cp "$SRC/images.zip" /content/data/images.zip
  unzip -q -o /content/data/images.zip -d /content/data
  rm -f /content/data/images.zip
fi
if [ ! -d "$IMG" ]; then                      # zip had a different top-level folder: find it and link it
  FOUND=$(find /content/data -maxdepth 4 -type d -name all_cropped_images_by_class | head -1)
  [ -n "$FOUND" ] || { echo "ERROR: all_cropped_images_by_class not found after unzip"; exit 1; }
  mkdir -p /content/data/images && ln -sfn "$FOUND" "$IMG"
fi

cp "$SHARED/crop_annotations.csv" /content/data/crop_annotations.csv
mkdir -p /content/data/splits_ours && cp -r "$SHARED/splits_ours/." /content/data/splits_ours/
pip install -q timm "albumentations==2.0.8" opencv-python-headless pyyaml scikit-learn pandas

echo "---- check ----"
ls "$IMG" | head -12
echo "crops: $(find "$IMG" -name '*.jpg' | wc -l)   split files: $(ls /content/data/splits_ours/ind | wc -l)"
python - <<'PY'
import pandas as pd
for n in ("holdout_train", "holdout_val", "test"):
    d = pd.read_csv(f"/content/data/splits_ours/ind/{n}.csv")
    print(n, len(d), "images,", d.new_tokens.nunique(), "people")
PY
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no GPU: Runtime > Change runtime type > T4"
