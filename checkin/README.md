# Midpoint check-in run (Zijian Zhang)

This folder holds the code, results and report for the team's midpoint check-in on Galaxy10 DECaLS. It trains 6 classical models and 6 deep models, with a majority-class baseline for reference. All models are scored on the validation split only. The test split was created but never evaluated.

> **Important: this run uses its own split, not the team's data v1 or data v2.**
> The check-in run was done before the team's frozen split was available. Its split (12,372 / 2,653 / 2,650 over all 17,675 images) is in `data_processed/splits.json`, and about 70% of v1's validation and test images are in this run's training set. The numbers below are therefore **not comparable** with results on the team split. The models still need to be rerun on data v2 (see the repository root `docs/DATA.md`).

## Layout

| Path | Contents |
|---|---|
| `src/` | Python pipeline (see the table below) |
| `slurm/` | Kamiak job scripts; `env.sh` is sourced by every job |
| `data_processed/` | Small outputs of data preparation: split indices, split counts, duplicate-check report, HDF5 inspection report, class weights, training-split channel statistics, per-image metadata |
| `results/` | Validation metrics, per-class results, confusion matrices, cross-validation results, run configs, sanity checks, training curves and job logs |
| `figures/` | Figures; `figures/doc/` holds the three figures used in the check-in post |
| `docs/CHECKIN_PLAN.md` | The plan this run followed |
| `docs/midpoint_summary.md` | Full write-up with every number, deviation and limitation |
| `docs/PROGRESS.md` | Time-stamped work log, including problems found and how they were handled |
| `docs/Midpoint_Checkin_Post.docx` | The team's check-in post with the three figures filled in |

Not included (too large or ignored by the repository `.gitignore`): the raw HDF5 file, `images_u8.npy` and other `.npy` arrays, `features/handcrafted.npz`, prediction files (`results/preds/*.npz`), model checkpoints (`results/ckpt/`, about 2 GB) and the conda environment.

## Pipeline

| Script | Step |
|---|---|
| `src/data.py` | Check the HDF5 file and convert it to a memory-mapped `images_u8.npy` plus `labels.npy` and `meta.csv` |
| `src/dedup_split.py` | Duplicate check (sky pairs and perceptual hash), group neighbours within 30″, stratified grouped 70/15/15 split |
| `src/blank_scan.py` | Find blank images |
| `src/eda.py` | Class distribution, sample grid and metadata figures |
| `src/features.py` | 20 hand-crafted morphology features (concentration, asymmetry, Gini, M20, axis ratio, colour and others) plus HOG, and figures F4-F5 |
| `src/classical.py` | On 70 features (20 morphology + 50 HOG principal components): logistic regression, k-NN, RBF SVM, random forest and XGBoost; 5-fold CV on the training split |
| `src/sanity.py` | Split overlap checks and a grid of augmented training images (the overfit tests run through `src/deep.py`) |
| `src/deep.py` | Custom CNN, ResNet-50 (with and without class weights), ConvNeXt-Tiny, ViT-Small and Swin-Tiny |
| `src/evaluate.py` | Metrics table, per-class results, confusion matrices and the H1 table |
| `src/explain.py` | Grad-CAM and attention examples |
| `src/figures.py`, `src/plotstyle.py`, `src/doc_figures.py` | Result figures and the three figures in the check-in post |
| `src/summary_numbers.py` | Prints the numbers quoted in the summary |
| `src/common.py` | Shared paths, constants and helpers |
| `src/bundle.py` | Builds the check-in zip bundle |

### Reproducing

1. Create a Python 3.11 environment; the package versions are in `results/env_freeze.txt`.
2. Download `Galaxy10_DECals_NoDuplicated.h5` from Zenodo record 10845026 (md5 `a920094d5e470e3705f4691c0d6dff54`) into `$PROJ/data/raw/`.
3. Set `PROJ` to the working directory. `src/common.py` and `slurm/env.sh` default to the original Kamiak path, and the `#SBATCH -o` lines in `slurm/*.sbatch` also use that path, so edit them before submitting.
4. Submit the jobs in this order: `prep`, `features`, `classical`, `sanity`, the `train_*` jobs, `evaluate`, `explain`. Every job was run with `--exclude=sn19`, and the deep models each used one A100 GPU.

The seed is 42 throughout, and every run used a single seed.

## Results (validation split, n = 2,653)

| Model | Accuracy | Macro F1 | Balanced accuracy | ROC AUC (OvR macro) |
|---|---|---|---|---|
| Majority baseline | 0.149 | 0.026 | 0.100 | 0.500 |
| k-NN | 0.455 | 0.403 | 0.407 | 0.817 |
| SVM (RBF) | 0.596 | 0.559 | 0.563 | 0.912 |
| Logistic regression | 0.617 | 0.595 | 0.630 | 0.919 |
| Random forest | 0.664 | 0.638 | 0.640 | 0.927 |
| XGBoost | 0.685 | 0.662 | 0.671 | 0.941 |
| Custom CNN (scratch) | 0.827 | 0.818 | 0.830 | 0.979 |
| ResNet-50 | 0.844 | 0.833 | 0.846 | 0.981 |
| ResNet-50 (no class weights) | 0.853 | 0.842 | 0.848 | 0.981 |
| ViT-Small | 0.870 | 0.858 | 0.866 | 0.984 |
| Swin-Tiny | 0.872 | 0.862 | 0.873 | 0.984 |
| **ConvNeXt-Tiny** | **0.882** | **0.871** | **0.880** | **0.986** |

Early look at H1 (validation recall on Disturbed and Merging): the CNN average is 0.617 / 0.927 and the transformer average is 0.627 / 0.916. With one seed and 162 Disturbed validation images, this difference is within noise and settles nothing.

See `docs/midpoint_summary.md` for per-class results, the deviations from the plan and the known limitations. The main deviations are:
- A perceptual-hash match counts as a duplicate only when the two images are also within 30″ on the sky. The literal plan rule would have dropped 416 distinct galaxies.
- Each pretrained model uses its own normalisation.
- The custom CNN overfit test needed more optimiser steps (1,200) to pass.

## Data v2 (same branch, repository root)

This branch also adds **data v2** at the repository root: `prepare_split_v2.py`, `validate_data_v2.py` and `metadata/data_v2/`. It is a minimal repair of the team's data v1 split.
- **The problem:** v1 checked sky neighbours only within 5″, so 47 groups of neighbouring galaxies, mostly Merging systems centred on different components, were split across partitions.
- **The repair:** v2 moves 87 images. Exclusions and per-class counts are identical to v1.
- **Details:** see the "Data preparation v2" section of `docs/DATA.md`.

## Provenance and review

- **Accountable person:** Zijian Zhang ran the pipeline, decided the deviations and must check the results before they are used in the final report.
- **Review status:** no teammate has reviewed this work yet. Please review data v2 before it replaces v1, because downstream preprocessing and EDA need to be refitted on the v2 training split.
- **Single-seed limits:** all results come from one seed and one split, and no hypothesis test was run.

Developed with Claude (AI): Claude Code (Anthropic) wrote most of the code, ran the jobs, drafted the summary and figures, and built data v2, under the direction of Zijian Zhang.
