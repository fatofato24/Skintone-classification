# STW baseline reproduction (SkinToneNet, ViT-S/16)

Goal: reproduce the SkinToneNet baseline from *Skin Tone in the Wild* (Matias et al., arXiv:2603.02475v2),
then use it as the base model for our own improvements.

## Status

| Part | State |
|---|---|
| Metrics (Acc, OOAcc, bAcc, wOOAcc) | implemented; unit-tested, incl. against the paper's Fig. 6 confusion matrix |
| Identity-level (IND) / image-level (STD) splits, custom test, 5-fold CV | implemented; unit-tested |
| ViT-S/16 model, augmentations, CE / weighted CE / ordinal CE, train + eval scripts | runs end-to-end on Colab (partial data) |
| Our variants V1-V5 (no colour aug, soft ordinal labels, lighting-consistency loss, DenseNet check) + robustness evaluation + aggregation | written, non-torch parts unit-tested; torch parts first run on Colab (see `tests/test_torch_smoke.py`) |
| Real data / real training | **not done** - needs the STW images + annotation CSV and a GPU |

## Run it (Colab / Kaggle / lab GPU)

```bash
pip install -r requirements.txt
pytest tests -q                              # metrics + splits + CPU end-to-end smoke test (synthetic data)

# 1. get data (see upstream README: https://github.com/rikunz/STW): Drive folder `images` + annotation CSV,
#    plus the licensed source sets if you rebuild crops yourself (CASIA needs an IdealTest account).
# 2. identity-level splits (prints counts - compare with paper: 42,313 images / 3,564 identities)
python scripts/make_splits.py --annotations data/splits/updated_annotations.csv --out data/splits_ours
# 3. edit configs/vit_small_baseline.yaml: data.image_root, data.path_column
python train.py --config configs/vit_small_baseline.yaml --seed 42
```
Outputs in `runs/<name>_seed<k>/`: `best.pt`, `history.csv`, `results.json` (all metrics + confusion matrices),
`preds_{val,test,custom_test}.csv` (per-image predictions for error/fairness analysis).

## Paper targets (ViT-S/16, STW test, IND split) - treat as a rough benchmark, not a pass/fail number

bAcc 0.449 / wOOAcc 0.901 (Tables 2, 3). Table 1 prints 0.43 / 0.87 for the same model, so the paper itself is not
fully consistent; run several seeds and report mean +- std.

## What the paper does NOT say (all [ASSUMED] in the config - report them as ours)

Optimizer, learning rate, batch size, epochs, image size, ImageNet checkpoint, augmentation probabilities/magnitudes,
LR-schedule details, which loss the best model used, how many images per identity are used per epoch.

## Interpretation choices to keep in mind

* **wOOAcc is ambiguous.** Eq. (1) literally weights an already per-class rate by 1/n_i again, so rare classes count
  twice. On the paper's own Fig. 6 matrix this gives 0.860, the plain macro-average gives 0.895, and Table 1 prints 0.87.
  We log both: `wooacc` (literal) and `wooacc_macro`.
* **Ordinal CE** `(1+(y_hat-y)^2/C)*CE`: we take `y_hat` = arg-max class, no gradient through the factor.
* **Custom test set** (10 identities/class, fewest photos, as upstream) is held out of train/val/test by default.
* Upstream repo caveats: README says code/data do not yet match the paper; no training script or weights; license not final.
  Respect each source dataset's own license.

## Helper scripts (no git clone needed)

```bash
python scripts/refactor_annotations.py --inp all_annotated_data.csv --out updated_annotations.csv   # upstream's fix-ups
python scripts/check_paths.py --csv updated_annotations.csv --image-root <images folder>            # do CSV paths resolve?
```

## If you only have the authors' Drive crops (partial data)

The Drive `images.zip` contains crops for Brazilian Faces/FEI, Faces94/95, FairFace and LFW only (~14k of 42k images).
CASIA Face-Africa (24,655 images, nearly all dark tones), CASIA V5 and CelebA must be obtained from their providers
and cropped with the upstream pipeline. Partial data is fine for testing the pipeline, NOT for reproducing STW:

```bash
python scripts/build_crop_annotations.py --annotations updated_annotations.csv \
    --crops-root data/images/all_cropped_images_by_class --out data/crop_annotations.csv --merge-cfa-cameras
python scripts/make_splits.py --annotations data/crop_annotations.csv --out data/splits_ours --keep-custom-in-train
```

## Complete dataset: crop the missing sources yourself

Download CASIA Face-Africa and CASIA V5 (IdealTest account) and CelebA (img_align_celeba), put them under one folder
(any layout; files are matched by path suffix), then on a machine with Python <= 3.12:

```bash
pip install mediapipe==0.10.21 opencv-python pandas tqdm
python scripts/crop_missing_faces.py --annotations updated_annotations.csv --raw-root <raw folder> \
    --crops-root <crops>/all_cropped_images_by_class --dry-run     # check how many raw files are found
python scripts/crop_missing_faces.py ... (same, without --dry-run)  # same crop geometry/detector as the authors
```
Zip the new crops, merge them into the Drive crops folder, then rerun build_crop_annotations.py and
make_splits.py (WITHOUT --keep-custom-in-train for the real run).


## Our study: is the baseline reading lighting instead of skin, and can we fix it?

Variants (each is a small file in `configs/` that inherits `configs/base_colab.yaml`):

| Variant | Change vs V0 | Question |
|---|---|---|
| `v0_baseline` | none (plain CE, our assumed augmentation) | reference |
| `v1_nocolor` | brightness/contrast and hue/saturation augmentation off | does colour jitter add label noise? |
| `v2_softord` | Gaussian soft ordinal labels (sigma = 1 MST level) | do near-misses stop hurting? |
| `v3_consist` | lighting-consistency loss (two views, second re-lit, symmetric KL) | does the model become lighting-invariant? |
| `v4_both` | V2 + V3 | do they combine? |
| `v5_densenet` | DenseNet121 instead of ViT-S/16 | is the architecture the bottleneck? |

Measured per run (`scripts/analyze_robustness.py`): clean bAcc / OOAcc / MAE, calibration (ECE), **lighting sensitivity**
(flip rate and mean shift in MST levels under dark / bright / gamma / warm / cool changes) and **identity consistency**
(spread of predictions across different photos of the same person). Lighting changes are synthetic (`stw/lighting.py`);
identity consistency uses real variation. See `docs/TEAM_WORKFLOW.md` for the Colab / GitHub / Drive routine.

### Reproduce the key results

```bash
# on Colab (T4): open notebooks/colab_run.ipynb, set VARIANT and SEEDS, run all cells. Equivalent commands:
bash scripts/colab_setup.sh
python train.py --config configs/v3_consist.yaml --seed 42 --run-name v3_consist_seed42 --out /content/drive/MyDrive/stw_runs/B
python scripts/analyze_robustness.py --run-dir /content/drive/MyDrive/stw_runs/B/v3_consist_seed42
python scripts/aggregate_results.py --runs-root /content/drive/MyDrive/stw_runs --out results/summary
```

### Build the frozen splits (once, by one person, then share via Drive `stw_shared/`)

```bash
python scripts/build_crop_annotations.py --annotations updated_annotations.csv \
    --crops-root /content/data/images/all_cropped_images_by_class --out /content/data/crop_annotations.csv --merge-cfa-cameras
python scripts/make_splits.py --annotations /content/data/crop_annotations.csv --out /content/data/splits_ours \
    [--keep-custom-in-train]     # use the flag if some MST class has fewer than ~40 identities
# then copy crop_annotations.csv and the splits_ours folder into Drive: MyDrive/stw_shared/
```
