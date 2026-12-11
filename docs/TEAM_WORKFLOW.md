# Team workflow (3 people, Colab + GitHub + shared Drive)

## The three places and what lives where

| Place | Holds | Never holds |
|---|---|---|
| **GitHub repo** | code, configs, tests, README, small result tables (`results/*.csv, *.md`), figures, report/slides sources | images, split CSVs with image paths of licensed data, `*.pt` checkpoints, run folders |
| **Shared Drive folder `stw_shared/`** (one copy, everyone has edit access) | `crop_annotations.csv`, `splits_ours/ind/*.csv` (the FROZEN splits) | anything generated per run |
| **Drive `stw_runs/<A|B|C>/`** (one folder per member) | every run: `<variant>_seed<k>/` with `best.pt, history.csv, results.json, robustness.json, preds_*.csv, config.yaml` | code |

Colab itself is disposable: when the runtime disconnects, `/content` is gone. Everything that matters is in GitHub (code) or Drive (data, runs).

## One-time setup (first hour)

1. **Member C** creates the GitHub repo (private until the course ends is fine), pushes this project, invites A and B as collaborators.
2. **Member C** builds the shared data ONCE (see `README.md`, "Build the frozen splits"), then puts into Drive `stw_shared/`:
   `crop_annotations.csv` and the `splits_ours/` folder. Nobody else regenerates splits.
3. Everyone: open `notebooks/colab_run.ipynb` in Colab (File > Open notebook > GitHub tab), set `REPO_URL`, `MEMBER`, `VARIANT`, run the cells.
4. **Member A** runs the quick check cell for V0 and V3 first and tells the others "go" (or reports the error).

## Git rules (keep it boring)

- `main` always runs. Never push half-finished work to it.
- Each person works on a branch: `git checkout -b member-A/<what>` (examples: `member-B/consistency-fix`, `member-C/report`). Open a pull request; one other person reads it before merging.
- Code changes that affect results (loss, augmentation, splits, metrics) must be announced in the group chat the same hour, because runs started before the change are no longer comparable.
- Commit small result files after each evening check-in: `python scripts/aggregate_results.py --runs-root <Drive>/stw_runs --out results/summary`, then commit `results/summary.csv` and `.md`.
- Tag the final state: `git tag final-experiments` (so the report can say exactly which code produced which numbers).

## Naming and bookkeeping

- Run folder = `<variant>_seed<k>` exactly (`v3_consist_seed42`). The aggregation script depends on it.
- Variant = one config file in `configs/`. A variant file changes only what it lists, so `git diff configs/v0_baseline.yaml configs/v3_consist.yaml` IS the description of the experiment.
- Same seeds for everyone (42, 43, 44). Same splits for everyone (frozen). Same `base_colab.yaml` unless the whole team agrees to change it.
- Keep a shared log (a Google Doc is fine): date, who, variant, seeds, finished or failed, one line on anything odd.

## Daily rhythm

1. Morning: `git pull` (the notebook does it), read the log.
2. Start your runs. While they train, work on your report section.
3. Evening, 15 minutes together: each person pastes their `aggregate_results` table, says what failed, and who needs what.
4. Before sleeping: make sure the next runs are queued or note why not.

## Who owns what (for the viva)

- **A: model and training.** `stw/model.py`, `stw/augment.py`, `train.py`, V0, V1 (+ V5 if time).
- **B: losses and robustness.** `stw/losses.py`, `stw/lighting.py`, `scripts/analyze_robustness.py`, V3, V4.
- **C: data, evaluation, writing.** `stw/splits.py`, `stw/metrics.py`, `scripts/aggregate_results.py`, V2, repo, report, slides.

Everyone must be able to explain the whole pipeline in simple words; swap explanations once before the presentation.

## Definition of done for an experiment

A variant counts when: (1) every planned seed has `results.json` and `robustness.json`, (2) it appears in `results/summary.md`, (3) the config that produced it is in git, (4) someone other than the runner has checked one number against `results.json`.
