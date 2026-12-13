# Skin or light? Does a skin-tone classifier read the skin, or the lighting?

Deep Learning semester project, NUST SEECS (BESE-14A), Group 9: Ayesha Zafar, Rida Waheed, Fatima Batool.
Instructor: Dr. Daud Abdullah. Lab instructor: Areeba Rameen.

We reproduce the SkinToneNet baseline (ViT-S/16, 10-class Monk Skin Tone) from *Skin Tone in the Wild*
(Matias et al., arXiv:2603.02475) on a partial dataset, then ask two questions:

1. Does the baseline partly read the lighting instead of the skin?
2. Can soft ordinal labels and a lighting-consistency loss help?

## Main results (test set, mean of 3 seeds: 42, 43, 44)

| Variant | What changes | Exact acc | Within 1 tone | MAE | ECE | Lighting flip rate |
|---|---|---|---|---|---|---|
| V0 | baseline | 0.467 | 0.945 | 0.595 | 0.301 | 14.2% |
| V1 | no colour augmentation | 0.476 | 0.939 | 0.590 | 0.282 | 17.3% |
| V2 | soft ordinal labels | 0.504 | 0.961 | 0.537 | 0.123 | 18.1% |
| V3 | lighting-consistency loss | 0.483 | 0.944 | 0.582 | 0.243 | 6.9% |
| V4 | V2 + V3 | 0.494 | 0.960 | 0.548 | 0.125 | 6.7% |

(V1 lighting and ECE columns use 2 seeds.) Full tables with per-group results and bootstrap intervals are in
`results/summary.md` and `results/summary_groups.md`. The report discusses what is and is not statistically clear.
Always predicting tone 3 already gives about 0.79 within-one-tone accuracy, so that column alone flatters.
V5 (DenseNet121) is prepared in `configs/` but was not run.

**Limits:** only 15 test people in tones 7-10, so no claims about dark skin; lighting changes are synthetic;
3 seeds; same-seed GPU runs differ slightly (numbers come from each run's `results.json`).

## Data

We use the authors' public crops: Brazilian Faces/FEI, Faces94/95, FairFace and LFW (14,278 faces, 1,878 people).
CASIA Face-Africa (access not approved in time), CASIA V5 and CelebA are **not** included, so this is not a full
reproduction of the paper. Images are not stored in this repo; respect each source dataset's licence.

Splits are by person (seed 42) and frozen in `data/splits_ours/` (see `data/SPLITS.md` for file checksums):
train 9,656 images / 1,201 people, validation 1,884 / 301, test 2,738 / 376.

## Repo layout

```
stw/            metrics, splits, model, augmentation, losses, lighting model, robustness, evaluation stats
configs/        one small YAML per variant (v0..v5), inherits base_colab.yaml
train.py        train one variant and seed
scripts/        make_splits, analyze_robustness, aggregate_results, make_figures, data helpers
notebooks/      colab_run.ipynb (one notebook for any variant and seed)
results/        summary.md, summary_groups.md, figures/
tests/          unit tests (metrics, splits, lighting, stats) and a CPU smoke test
docs/           TEAM_WORKFLOW.md
```

## Reproduce

Needs a GPU (we used a Colab T4). One run takes about 15-30 minutes.

```bash
pip install -r requirements.txt
pytest tests -q                                   # no GPU or real data needed

# 1. data: put crops and the frozen splits where configs/base_colab.yaml expects them
bash scripts/colab_setup.sh                       # Colab: mounts Drive, copies data, installs packages

# 2. train one variant and seed (repeat for v0..v4 and seeds 42, 43, 44)
python train.py --config configs/v3_consist.yaml --seed 42 --run-name v3_consist_seed42 --out runs/

# 3. lighting robustness and calibration for that run
python scripts/analyze_robustness.py --run-dir runs/v3_consist_seed42

# 4. tables with person-level bootstrap intervals, then figures
python scripts/aggregate_results.py --runs-root runs --out results/summary --bootstrap 2000 --baseline v0_baseline
python scripts/make_figures.py --runs-root runs --out results/figures
```

Each run writes `best.pt`, `history.csv`, `results.json`, `robustness.json` and per-image predictions
(`preds_val.csv`, `preds_test.csv`). Colab and Drive routine for the team: `docs/TEAM_WORKFLOW.md`.

## Setup notes and assumptions

The paper does not give optimiser, learning rate, batch size, epochs, image size or augmentation settings, so these
are our choices: timm `vit_small_patch16_224` (ImageNet-pretrained, full fine-tune), AdamW lr 5e-5, weight decay 0.05,
batch 64, up to 20 epochs, early stopping (patience 5) on validation off-by-one accuracy, 224 px, mixed precision.

**Paper numbers are a rough benchmark only.** The paper reports ViT-S/16 bAcc 0.449 and wOOAcc 0.901 on its full
test set; Table 1 prints different numbers for the same model. Our partial data and split differ, and the paper's
inverse-frequency-weighted off-by-one metric (wOOAcc) is unstable on our small classes, so we do not compare directly.
Both a literal and a macro-averaged version are logged (`wooacc`, `wooacc_macro`).

## Our additions

- `stw/lighting.py`: lighting model `clip((x/255)^gamma * gain * colour_scale)`. Training uses random strengths
  (gain 1 +/- 0.4, gamma exp(+/-0.35), temperature exp(+/-0.14)); test presets are dark, bright, low gamma,
  high gamma, warm and cool.
- `stw/losses.py`: Gaussian soft ordinal cross-entropy (sigma = 1 tone) and symmetric KL between a normal and a
  relit view (weight 1).
- `stw/evalstats.py`: person-level bootstrap (2,000 resamples) for paired differences against V0.

## Team

| Member | Qalam ID | Main work |
|---|---|---|
| Ayesha Zafar | 456989 | baseline reproduction, data and splits, V0/V1 runs |
| Rida Waheed | 462119 | lighting model, V3/V4, robustness analysis |
| Fatima Batool | 463405 | soft labels (V2), group analysis, literature |

(Confirm these rows match the report's contribution section.)

## Credits

Method and data from Matias et al. (STW). Source datasets: FEI, Faces94/95, FairFace, LFW (CASIA Face-Africa and
CelebA not used). Model weights via timm.