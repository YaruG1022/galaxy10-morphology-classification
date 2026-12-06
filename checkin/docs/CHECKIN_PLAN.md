# Galaxy10 DECaLS: Midpoint Check-in Experiment Plan

You are running the experiments for a course project (CptS 575, team "Team Galaxy").
Project: classify galaxy images into 10 morphology classes and compare three method
families on the same split: (1) classical ML on hand-crafted features, (2) a CNN trained
from scratch, (3) pretrained CNNs and Vision Transformers fine-tuned on our data.

The goal of this run is to produce everything the midpoint check-in needs: cleaned data
with a fixed split, EDA figures, hand-crafted features, preliminary results for all
planned models (one seed each), comparison figures, and a factual summary file.

Work through the steps in order. Tick them off in `PROGRESS.md` as you go.

---

## 0. Ground rules (read first)

1. **Never evaluate on the test split.** Create and save it now, but every number in this
   run is computed on the validation split. Implement evaluation so that passing
   `--split test` raises an error unless an explicit `--final` flag is given. We will not
   use `--final` in this run.
2. **No heavy compute on login nodes.** Downloads and small checks are fine on the login
   node; feature extraction, training and evaluation go through SLURM jobs.
3. **Reproducible.** Seed 42 everywhere. Save the split indices, configs, package
   versions (`pip freeze > results/env_freeze.txt`) and logs.
4. **Stop and report instead of improvising.** If a step fails or a result looks wrong
   (for example a deep model below 40% validation accuracy, or classical models beating
   all pretrained models), run the sanity checks in section 7.3 first. If you change
   anything in this plan (model, hyperparameter, split ratio), record it under
   "Deviations" in the summary.
5. **Keep it simple.** No hyperparameter sweeps for the deep models in this run.

---

## 1. Environment

1. Inspect the machine and record the results in `PROGRESS.md`:
   `hostname`, `sinfo -s`, `sinfo -o "%P %G %l %a"` (find GPU partitions and time
   limits), disk quota (`quota -s` or `df -h $HOME`), and free space on scratch/project
   filesystems.
2. Pick a project directory `$PROJ` on a filesystem with at least 20 GB free (do not use
   home if its quota is small). Use this layout:

```
$PROJ/
  data/raw/                      # downloaded .h5
  data/processed/                # images_u8.npy, labels.npy, meta.csv, splits.json, dup_report.json, class_weights.json
  features/                      # handcrafted.npz, feature_names.json
  src/                           # data.py, dedup_split.py, eda.py, features.py, classical.py, deep.py, evaluate.py, figures.py
  slurm/                         # one .sbatch per job
  results/                       # metrics_val.csv, per_class_val.csv, preds/, logs/, ckpt/
  figures/
  PROGRESS.md
  midpoint_summary.md
```

3. Create a conda environment `galaxy` (Python 3.11) with: torch and torchvision (CUDA
   build that matches the GPU driver), timm, h5py, numpy, pandas, scipy, scikit-learn,
   scikit-image, xgboost, ImageHash, pillow, matplotlib, seaborn, umap-learn, tqdm,
   pyyaml, and grad-cam (optional, for section 8 F12).
4. Point all caches inside `$PROJ`: `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`.
5. If the GPU partition is preemptible (for example Kamiak's backfill partition), every
   training script must save a checkpoint each epoch and resume automatically; submit
   GPU jobs with `--requeue`.

---

## 2. Data and weights (login node)

1. Read the file list and checksums from the Zenodo API:
   `curl -s https://zenodo.org/api/records/10845026`
   Download **`Galaxy10_DECals_NoDuplicated.h5`** (about 2.7 GB) with `wget -c` into
   `data/raw/` and verify its checksum against the API value. Do **not** use the
   original `Galaxy10_DECals.h5`; the instructor asked us to use the deduplicated release.
2. Pre-download the pretrained weights so compute jobs can run offline
   (then set `HF_HUB_OFFLINE=1` in the job scripts):
   - `resnet50.a1_in1k`
   - `convnext_tiny.fb_in1k`
   - `vit_small_patch16_224.augreg_in1k`
   - `swin_tiny_patch4_window7_224.ms_in1k`

   All four are ImageNet-1k-only weights on purpose, so that differences between them
   reflect architecture rather than pretraining data. If a tag does not exist, list the
   options with `timm.list_pretrained('<arch>*')`, pick the closest ImageNet-1k tag, and
   record it as a deviation.
3. If the download is blocked, stop and report.

---

## 3. Load, inspect, duplicate check, split (CPU job, about 32 GB RAM)

### 3.1 Inspect and convert
- Print the keys, shapes and dtypes. Expected: `images` (N, 256, 256, 3) uint8, `ans`
  (N,), `ra`, `dec`, `redshift`, `pxscale`.
- Class names (index order): 0 Disturbed, 1 Merging, 2 Round Smooth,
  3 In-between Round Smooth, 4 Cigar-Shaped Smooth, 5 Barred Spiral,
  6 Unbarred Tight Spiral, 7 Unbarred Loose Spiral, 8 Edge-on without Bulge,
  9 Edge-on with Bulge.
- Record N and the per-class counts. Check the metadata for NaN, negative or placeholder
  values and record how many.
- Read the images in chunks and write `data/processed/images_u8.npy` with
  `np.lib.format.open_memmap` (so later jobs can memory-map it). Save `labels.npy` and
  `meta.csv` (index, label, ra, dec, redshift, pxscale).

### 3.2 Duplicate check (verification; the file should already be clean)
1. **Sky position:** convert (ra, dec) to unit vectors, build a `scipy.spatial.cKDTree`,
   and find all pairs closer than 30 arcsec (chord = 2 sin(theta/2)). Report pair counts
   below 1, 3, 10 and 30 arcsec.
2. **Image hash:** `imagehash.phash` on each image converted to 64x64 grayscale. Store
   hashes as 64-bit integers and compute pairwise Hamming distances in chunks with
   numpy. Report pairs with distance <= 2.
3. **Rule:**
   - Pairs below 1 arcsec or with hash distance <= 2 are the same object. Keep the lowest
     index and drop the rest. If their labels disagree, drop all of them and log it.
   - Pairs between 1 and 30 arcsec are different galaxies whose cutouts may overlap
     (for example merging pairs). Keep them, but put them in the same **group** so they
     land in the same split.
4. Save `dup_report.json` with all counts and the dropped indices.

### 3.3 Split
- `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` on labels and groups
  (singletons are their own group). Folds 0-13 become train, 14-16 validation, 17-19
  test (about 70/15/15).
- Save `splits.json` (index lists) and a per-class count table for each split.
- Class weights from the training counts: `w_c = N_train / (K * n_c)`. Save
  `class_weights.json`.

---

## 4. EDA figures (CPU)

Save every figure to `figures/` as PNG at 200 dpi, readable at half-page width, with
class names (not numbers) on the axes.

- **F1 `class_distribution.png`**: images per class after deduplication, bars split or
  grouped by train/val/test, counts annotated, largest-to-smallest ratio in the title.
- **F2 `sample_grid.png`**: 10 rows (classes) x 8 random training images, class name at
  the left of each row.
- **F3 `metadata_by_class.png`**: box plots of redshift and pxscale per class.

For each figure, write one or two sentences in the summary about what it shows.

---

## 5. Hand-crafted features (CPU job, joblib over all cores)

Simplified versions of standard galaxy-morphology measures (say "simplified" in the
summary). Per image:

**Preprocessing.** `x` = mean of the 3 channels as float in [0, 1]. Background `b` =
median of the four 16x16 corner patches, noise `s_b` = 1.4826 x MAD of the same pixels.
`x1 = x - b`. `xs` = `x1` smoothed with a 3x3 uniform filter. Segmentation mask `M` =
the connected component of the pixels where `xs > 2 s_b` that contains the brightest
pixel of `xs` in the central 32x32 region; if it is empty or smaller than 20 pixels,
use a disk of radius 24 at the image center and count these fallbacks. Centroid =
flux-weighted centroid of `max(x1, 0)` inside `M`.

**Features (20 "astronomy" features + 50 HOG components):**
- Radii `r20`, `r50`, `r80`: radius from the centroid enclosing 20/50/80% of the flux in
  `M`. Concentration `C = 5 log10(r80 / r20)`.
- Asymmetry `A = sum |x1 - R180(x1)| / (2 sum |x1|)` over `M` union its 180-degree
  rotation, rotating about the centroid (shift the centroid to the image center with
  `scipy.ndimage.shift`, then rotate by 180 degrees).
- Smoothness `S = sum_M max(x1 - box(x1), 0) / sum_M max(x1, 0)`, box filter width
  `max(3, round(0.25 * r50))`.
- Gini `G` over the sorted values `v_1 <= ... <= v_n` of `|x1|` in `M`:
  `G = sum_i (2i - n - 1) v_i / ((n - 1) sum_i v_i)`.
- `M20`: `log10` of the second moment of the brightest pixels holding 20% of the flux,
  divided by the total second moment, both about the centroid.
- Shape: flux-weighted second moments over `M`; eigenvalues `l1 >= l2`; axis ratio
  `q = sqrt(l2 / l1)`. Keep the orientation angle only for HOG alignment, not as a
  feature.
- Size: `r50`, `r80` already included, plus segmentation area in pixels.
- Color (10): for each channel, mean inside `r < r50` (inner) and `r50 <= r < r80`
  (outer), each divided by the 3-channel mean of that region (6 values), plus the
  differences ch0 - ch1 and ch1 - ch2 for inner and outer (4 values).
- HOG: rotate the grayscale image so the major axis is horizontal (`scipy.ndimage.rotate`,
  `reshape=False`), resize to 64x64, `skimage.feature.hog(orientations=9,
  pixels_per_cell=(8, 8), cells_per_block=(2, 2))` (1764 values). The PCA to 50
  components is fitted **on the training split only**, inside the classical pipeline.

Save `features/handcrafted.npz` (raw values before scaling/PCA) and
`feature_names.json`. Record runtime and the number of segmentation fallbacks.

Figures:
- **F4 `gini_m20.png`**: Gini vs M20 for the training set, 2x5 small multiples, each
  class highlighted in color over all other points in light gray.
- **F5 `feature_boxplots.png`**: concentration, asymmetry and axis ratio per class.

The metadata (redshift, pxscale) is **not** a model input in this run, so every model
sees only the image.

---

## 6. Classical models (CPU job)

Pipeline: `StandardScaler` on the 20 astronomy features; `StandardScaler` then
`PCA(50)` on the 1764 HOG values; concatenate; then the model. Use balanced class
weights where supported and sample weights for XGBoost.

Tune with 5-fold stratified cross-validation **on the training split only**, scoring =
macro F1, small grids:

| Model | Grid |
|---|---|
| Logistic regression (multinomial, max_iter 3000) | C in {0.01, 0.1, 1, 10} |
| k-nearest neighbors (weights="distance") | k in {5, 15, 31} |
| SVM, RBF kernel (probability=True) | C in {1, 10, 30}; gamma in {"scale", 0.01} |
| Random forest (500 trees, class_weight="balanced_subsample") | max_depth in {None, 20}; min_samples_leaf in {1, 3} |
| XGBoost (tree_method="hist", lr 0.05, subsample 0.8, colsample 0.8) | max_depth in {4, 6}; up to 2000 trees with early stopping on a 10% holdout taken from train |

Refit each model on the full training split with its best parameters, predict
probabilities on the validation split, save them to `results/preds/<model>_val.npz`.
Also add a **majority-class baseline** (always predicts the largest class).

- **F6 `feature_importance.png`**: top 20 features by permutation importance on the
  validation split for the best tree model, with readable feature names (group the HOG
  components as "HOG-PCk").

---

## 7. Deep models (GPU, one job per model, 1 GPU, 8 CPUs, 32 GB RAM, time 4 h)

### 7.1 Common setup
- Dataset reads `images_u8.npy` with `mmap_mode="r"`; 8 DataLoader workers.
- Training transforms: to float in [0, 1], `RandomRotation(180, fill=0)`,
  `RandomHorizontalFlip`, `RandomVerticalFlip`, `Resize(224, antialias=True)`.
  Evaluation: `Resize(224)` only. **No color jitter** (galaxy color carries physical
  information). Normalize with ImageNet mean/std for pretrained models and with the
  training-split channel mean/std for the scratch CNN.
- Loss: cross-entropy with the class weights from `class_weights.json`.
- AdamW, cosine schedule with linear warmup, bf16 autocast, gradient clipping at 1.0.
- After every epoch: evaluate on validation, log train loss/accuracy and validation
  loss/accuracy/macro F1 to `results/logs/<model>.csv`, keep the checkpoint with the best
  validation macro F1, and save a resumable "last" checkpoint.
- Seed 42, one seed per model in this run.
- Record parameter count, GPU type and wall-clock training time.

### 7.2 Models (run in this priority order)

| Priority | Run name | Model | Epochs | LR | Weight decay | Warmup | Notes |
|---|---|---|---|---|---|---|---|
| must | `resnet50` | `resnet50.a1_in1k` | 15 | 3e-4 | 0.05 | 1 | batch 64 |
| must | `vit_small` | `vit_small_patch16_224.augreg_in1k` | 15 | 1e-4 | 0.05 | 2 | batch 64, drop_path 0.1 |
| must | `custom_cnn` | own CNN (below) | 40 | 1e-3 | 1e-4 | 2 | batch 128 |
| should | `convnext_tiny` | `convnext_tiny.fb_in1k` | 15 | 2e-4 | 0.05 | 1 | batch 64, drop_path 0.1 |
| should | `swin_tiny` | `swin_tiny_patch4_window7_224.ms_in1k` | 15 | 1e-4 | 0.05 | 2 | batch 64, drop_path 0.1 |
| could | `resnet50_noweight` | same as `resnet50` | 15 | 3e-4 | 0.05 | 1 | plain cross-entropy, no class weights (imbalance ablation) |

Custom CNN: 5 blocks with channels 32, 64, 128, 256, 512; each block is
(conv3x3, BN, ReLU) x 2 then 2x2 max-pool; then global average pooling, dropout 0.3,
linear layer to 10 classes.

If the partition allows, submit the jobs in parallel.

### 7.3 Sanity checks (run once before the full runs)
- **Overfit test:** train `resnet50` and `custom_cnn` on 256 training images for 30
  epochs without augmentation. Training accuracy must exceed 95%. If not, there is a bug
  in data loading, labels or the training loop; fix it before continuing.
- Save a 4x4 grid of augmented training images to `figures/check_augment.png` and
  confirm that the galaxies stay centered and the labels match the class names.
- Confirm that train/val/test indices do not overlap and that no dropped duplicate
  appears in any split.

---

## 8. Evaluation and comparison (CPU)

For every model on the **validation split**: accuracy, macro F1, balanced accuracy,
macro one-vs-rest ROC-AUC, per-class precision/recall/F1, row-normalized confusion
matrix, parameter count, training time.

- `results/metrics_val.csv`: one row per model (include the majority baseline).
- `results/per_class_val.csv`: model x class, with recall and F1.

Figures:
- **F7 `model_comparison.png`**: macro F1 and accuracy per model, grouped and ordered by
  family (classical, scratch CNN, pretrained CNN, pretrained transformer), dashed line for
  the majority baseline.
- **F8 `per_class_recall.png`**: per-class recall for four representatives (best
  classical model, custom CNN, best pretrained CNN, best transformer); highlight
  Disturbed and Merging.
- **F9 `confusion_best.png`**: row-normalized confusion matrix of the best model, class
  names on both axes, values printed in the cells.
- **F10 `learning_curves.png`**: training vs validation macro F1 per epoch for each deep
  model (small multiples).
- **F11 (could) `gradcam_examples.png`**: Grad-CAM for ResNet-50 and an attention map for
  ViT-Small on 4 validation galaxies (2 Merging, 2 Disturbed; include at least one
  misclassified).

**Early look at hypothesis H1** (transformers beat CNNs of similar size on Disturbed and
Merging): a small table with the recall on these two classes for ResNet-50, ConvNeXt-Tiny,
ViT-Small and Swin-Tiny, plus the CNN average and the transformer average. Label it
"preliminary: one seed, validation split". Do not draw a conclusion from it.

---

## 9. Deliverable: `midpoint_summary.md`

Write it factually; every claim must come from a number in the results.

1. **Data:** N loaded, duplicate-check counts at each threshold, how many were dropped,
   final split sizes, per-class counts per split, class weights, metadata issues.
2. **Data preparation and features:** what was done (conversion, duplicate check, grouped
   split, normalization, augmentation), the 70 features in groups, runtime, segmentation
   fallbacks.
3. **Results table (validation):** model, family, accuracy, macro F1, balanced accuracy,
   ROC-AUC, parameters, training time. Mark the best model.
4. **Per-class recall** for the four representatives, and the H1 early-look table.
5. **Observations** (5 to 8 bullets, each tied to numbers): what works, what does not,
   which classes are confused with which, what the learning curves show, the effect of
   class weights if `resnet50_noweight` was run.
6. **Problems encountered and deviations from this plan.**
7. **Figures:** every file in `figures/` with a one-line caption.
8. **Environment:** GPU type, key package versions, total GPU hours used.

Finally, zip `midpoint_summary.md`, `figures/`, `results/metrics_val.csv`,
`results/per_class_val.csv`, `results/logs/` and `data/processed/dup_report.json` into
`$PROJ/checkin_bundle.zip` and print its path.

---

## 10. Rough time budget

Conversion and duplicate check: about 10 min CPU. Features: 10-20 min on 16+ cores.
Classical models with CV: 30-60 min CPU. Deep models on an A100/H100: custom CNN about
15-25 min, each pretrained model about 15-30 min, so about 2-3 GPU hours in total.
