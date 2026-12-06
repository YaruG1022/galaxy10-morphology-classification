# Galaxy10 DECaLS — midpoint check-in summary (Team Galaxy, CptS 575)

All numbers below are on the **validation split** (one seed, seed 42). The test split was created and saved but never evaluated.

## 1. Data

- **File:** `Galaxy10_DECals_NoDuplicated.h5` from Zenodo record 10845026 (2,726,423,918 bytes, md5 `a920094d5e470e3705f4691c0d6dff54`, matches the API value).
- **N loaded:** 17,675 images, 256×256×3 uint8, with `ans`, `ra`, `dec`, `redshift`, `pxscale`.
- **Duplicate check (pairs):**

  | Check | Count |
  |---|---|
  | Sky pairs < 1″ | 0 |
  | Sky pairs < 3″ | 6 |
  | Sky pairs < 10″ | 67 |
  | Sky pairs < 30″ | 120 |
  | pHash pairs, Hamming ≤ 2 | 382 (31 at distance 0, 0 at 1, 351 at 2) |

- **Dropped:** 0 images (see Deviations: the literal hash rule would have dropped 416 images, but every hash match was a collision between different galaxies).
- **Groups:** 116 multi-member groups (234 images, max size 3) from the 1–30″ pairs; none straddles two splits.
- **Split sizes:** train 12,372 / val 2,653 / test 2,650 (70.0 / 15.0 / 15.0 %), `StratifiedGroupKFold(20)`, folds 0–13 / 14–16 / 17–19.

  | Class | Train | Val | Test | Class weight |
  |---|---|---|---|---|
  | Disturbed | 757 | 162 | 162 | 1.634 |
  | Merging | 1,296 | 279 | 278 | 0.955 |
  | Round Smooth | 1,848 | 396 | 396 | 0.669 |
  | In-between Round Smooth | 1,415 | 303 | 303 | 0.874 |
  | Cigar-Shaped Smooth | 232 | 51 | 50 | 5.333 |
  | Barred Spiral | 1,428 | 306 | 306 | 0.866 |
  | Unbarred Tight Spiral | 1,277 | 273 | 273 | 0.969 |
  | Unbarred Loose Spiral | 1,820 | 390 | 390 | 0.680 |
  | Edge-on without Bulge | 993 | 213 | 213 | 1.246 |
  | Edge-on with Bulge | 1,306 | 280 | 279 | 0.947 |
  | **Total** | **12,372** | **2,653** | **2,650** | |

  Class weights are `w_c = N_train / (K · n_c)`. Largest/smallest class = 2,640 / 333 = 7.9×.
- **Metadata issues:**
  - `redshift`: 92 NaN, 1 negative (−1.2e−4), 2 exactly zero, 7 above 0.5 (max 1.44; the 99.9th percentile is 0.22).
  - `pxscale` takes only two values: 0.262″/px (16,866 images) and 0.524″/px (809).
  - `ra`/`dec` are clean.
  - Metadata is not a model input in this run.
- **Data-quality finding:** image #11475 (Unbarred Tight Spiral, train split) is completely blank (every pixel = 32). It was kept for this run.

## 2. Data preparation and features

- **Conversion:** chunked HDF5 → `images_u8.npy` written with `open_memmap`, so every later job memory-maps it. `labels.npy` and `meta.csv` are saved alongside. Step 3 took 52 s (conversion) + 43 s (duplicate check and split) on 16 cores.
- **Duplicate check:**
  - Sky check: KD-tree on unit vectors.
  - Image check: 64-bit pHash of 64×64 grayscale images, with all pairwise Hamming distances computed in chunks.
  - Grouped split: 1–30″ neighbours share a group, so they always land in the same split.
- **Normalisation:**
  - Pretrained models use each checkpoint's own normalisation: ImageNet mean/std for ResNet-50, ConvNeXt-Tiny and Swin-Tiny; 0.5/0.5 for the AugReg ViT-Small.
  - The scratch CNN uses training-split channel mean (0.1675, 0.1626, 0.1589) and std (0.1287, 0.1180, 0.1116).
- **Augmentation (training only):** done on the GPU in batches.
  - Random rotation, uniform in ±180°, bilinear, zero fill.
  - Horizontal and vertical flips (p = 0.5 each).
  - Antialiased resize 256 → 224.
  - No colour jitter.
  - Evaluation uses the resize only.
- **Hand-crafted features (simplified versions of the standard measures), 70 in total:**
  - Pre-processing:
    - Grey image is the 3-channel mean.
    - Background and noise come from the four 16×16 corners (median, 1.4826·MAD).
    - Segmentation mask: 3×3-smoothed image above 2σ, connected component through the brightest central pixel.
    - Centroid is flux-weighted.
  - 20 astronomy features:
    - Size: r20, r50, r80, segment area.
    - Light profile: concentration C.
    - Asymmetry A (180° about the centroid) and smoothness S.
    - Gini G and M20.
    - Axis ratio q.
    - 10 colour features: 6 channel ratios inner (r < r50) and outer (r50 ≤ r < r80), plus 4 channel differences.
  - 50 HOG components:
    - HOG with 9 orientations, 8×8 cells, 2×2 blocks, computed on the grey image rotated to put the major axis horizontal and resized to 64×64 (1,764 values).
    - PCA to 50 components fitted on the training split only, inside the classical pipeline.
  - Runtime: 8.3 s on 32 cores (≈ 20 ms per image on one core).
  - Segmentation fallbacks: 1 image (disk of radius 24). It is the blank image #11475, which also needed the noise floor and gives NaN A and G; those are median-imputed in the classical pipeline.

## 3. Results table (validation split, n = 2,653, one seed)

| Model | Family | Accuracy | Macro F1 | Balanced acc. | ROC-AUC (OvR, macro) | Parameters / size | Training time | Hardware |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | baseline | 0.149 | 0.026 | 0.100 | 0.500 | – | – | CPU |
| Logistic regression (C = 1) | classical | 0.617 | 0.595 | 0.630 | 0.919 | 710 coefficients | 4 s | CPU (32 cores) |
| k-NN (k = 15) | classical | 0.455 | 0.403 | 0.407 | 0.817 | stores 12,372 × 70 values | 2 s | CPU |
| SVM, RBF (C = 10, γ = scale) | classical | 0.596 | 0.559 | 0.563 | 0.912 | 10,886 support vectors | 36 s | CPU |
| Random forest (depth None, leaf 3) | classical | 0.664 | 0.638 | 0.640 | 0.927 | 1.53 M tree nodes | 4 s | CPU |
| XGBoost (depth 6, 209 rounds) | classical | 0.685 | 0.662 | 0.671 | 0.941 | 0.17 M tree nodes | 46 s | CPU |
| Custom CNN | scratch CNN | 0.827 | 0.818 | 0.830 | 0.979 | 4.72 M | 275 s | 1× A100-40GB |
| ResNet-50 | pretrained CNN | 0.844 | 0.833 | 0.846 | 0.981 | 23.53 M | 147 s | 1× A100-40GB |
| ResNet-50, no class weights (ablation) | pretrained CNN | 0.853 | 0.842 | 0.848 | 0.981 | 23.53 M | 146 s | 1× A100-40GB |
| **ConvNeXt-Tiny — best** | pretrained CNN | **0.882** | **0.871** | **0.880** | **0.986** | 27.83 M | 226 s | 1× A100-40GB |
| ViT-Small | pretrained transformer | 0.870 | 0.858 | 0.866 | 0.984 | 21.67 M | 127 s | 1× A100-40GB |
| Swin-Tiny | pretrained transformer | 0.872 | 0.862 | 0.873 | 0.984 | 27.53 M | 259 s | 1× A100-40GB |

**Training time:**
- Classical models: the refit on the full training split (tuning added 3–179 s per model; the whole classical job took 6.5 min on 32 cores).
- Deep models: summed epoch time, i.e. training plus one validation pass per epoch.

**How the numbers were selected:**
- Deep-model numbers come from the checkpoint with the best validation macro F1. Selecting on the same split makes them slightly optimistic.
- Classical hyper-parameters were chosen by 5-fold CV on the training split only. CV macro F1 vs validation: XGBoost 0.652 vs 0.662, random forest 0.625 vs 0.638, logistic regression 0.588 vs 0.595.

## 4. Per-class recall (validation)

| Class (val n) | Best classical: XGBoost | Custom CNN | Best pretrained CNN: ConvNeXt-Tiny | Best transformer: Swin-Tiny |
|---|---|---|---|---|
| Disturbed (162) | 0.395 | 0.556 | 0.654 | 0.617 |
| Merging (279) | 0.853 | 0.875 | 0.921 | 0.910 |
| Round Smooth (396) | 0.854 | 0.944 | 0.955 | 0.944 |
| In-between Round Smooth (303) | 0.772 | 0.865 | 0.937 | 0.927 |
| Cigar-Shaped Smooth (51) | 0.608 | 0.922 | 0.941 | 0.961 |
| Barred Spiral (306) | 0.529 | 0.824 | 0.882 | 0.899 |
| Unbarred Tight Spiral (273) | 0.560 | 0.861 | 0.853 | 0.864 |
| Unbarred Loose Spiral (390) | 0.495 | 0.590 | 0.744 | 0.705 |
| Edge-on without Bulge (213) | 0.845 | 0.911 | 0.948 | 0.944 |
| Edge-on with Bulge (280) | 0.796 | 0.954 | 0.968 | 0.961 |

**Early look at H1: preliminary, one seed, validation split.** H1 says transformers beat CNNs of similar size on Disturbed and Merging. No conclusion is drawn from this table.

| Model | Type | Recall Disturbed | Recall Merging |
|---|---|---|---|
| ResNet-50 | CNN | 0.580 | 0.932 |
| ConvNeXt-Tiny | CNN | 0.654 | 0.921 |
| ViT-Small | transformer | 0.636 | 0.921 |
| Swin-Tiny | transformer | 0.617 | 0.910 |
| CNN average | | 0.617 | 0.927 |
| Transformer average | | 0.627 | 0.916 |

## 5. Observations

- **Pretrained models are the strongest family.**
  - All four reach macro F1 0.833–0.871.
  - The best, ConvNeXt-Tiny, reaches 0.871 macro F1, 0.882 accuracy and 0.986 ROC-AUC.
  - The best classical model, XGBoost, reaches 0.662 macro F1. The majority baseline reaches 0.026 macro F1 and 0.149 accuracy.
  - No deep model is near the 40 % sanity threshold: the lowest deep accuracy is 0.827, from the custom CNN.
- **The scratch CNN comes close to ResNet-50, but needs more epochs.**
  - Macro F1 is 0.818 vs 0.833, with 4.7 M vs 23.5 M parameters.
  - It needs 40 epochs instead of 15.
  - It starts slowly: validation macro F1 at epoch 5 is 0.360, vs 0.787–0.836 for the pretrained models.
  - Its best epoch is 39 of 40.
- **Disturbed and Unbarred Loose Spiral are the hardest classes for every model.**
  - Disturbed recall: 0.395 (XGBoost), 0.556 (custom CNN), 0.580–0.654 (pretrained).
  - Unbarred Loose Spiral recall: 0.495 (XGBoost), 0.590 (custom CNN), 0.744 (ConvNeXt-Tiny), 0.705 (Swin-Tiny).
  - The same three confusions top the list for ConvNeXt-Tiny, Swin-Tiny and the custom CNN:

    | Confusion (row-normalised) | ConvNeXt-Tiny | Swin-Tiny | Custom CNN |
    |---|---|---|---|
    | Unbarred Loose → Unbarred Tight Spiral | 9.5 % | 12.8 % | 16.4 % |
    | Disturbed → Unbarred Loose Spiral | 9.3 % | 12.3 % | 13.0 % |
    | Unbarred Loose Spiral → Disturbed | 7.7 % | 8.2 % | 11.8 % |
- **Merging is easy despite being an "interacting" class.**
  - Pretrained recall is 0.910–0.932.
  - In the feature space Merging also stands apart: median M20 is −1.10, vs −1.49 to −1.67 for the other classes.
- **The simplified hand-crafted features separate shape well but spiral sub-types poorly.**
  - XGBoost recall on Barred, Tight and Loose spirals is only 0.53, 0.56 and 0.50.
  - Its largest confusions:
    - Disturbed → Unbarred Loose Spiral: 23.5 %
    - Unbarred Tight → Unbarred Loose Spiral: 17.9 %
    - Cigar-Shaped Smooth → Edge-on with Bulge: 13.7 %
  - The most important features by permutation importance (drop in validation macro F1) are axis ratio q (0.129), HOG-PC1 (0.098), M20 (0.078) and asymmetry A (0.072).
  - Pretrained models gain the most on Cigar-Shaped Smooth, the smallest class: recall 0.941–0.961 vs 0.608 for XGBoost.
- **The learning curves show only mild overfitting.**
  - At the last epoch, training macro F1 (augmented batches, running) exceeds validation by 0.043–0.053 for every deep model.
  - Validation loss is lowest at epochs 13–15 of 15 for the pretrained models and at epoch 36 of 40 for the custom CNN, so it does not rise within the schedule.
- **Class weights did not help ResNet-50 in this one-seed comparison.**
  - Without weights: accuracy 0.853, macro F1 0.842, balanced accuracy 0.848. With weights: 0.844, 0.833 and 0.846.
  - Weighting raised recall on the rarest class, Cigar-Shaped Smooth, from 0.902 to 0.922, but lowered its precision from 0.807 to 0.770.
  - It also cut Disturbed precision from 0.622 to 0.516.
  - The differences are about 0.01, which may be within seed-to-seed variation; that variation has not been measured yet.
- **H1 is undecided at this point.**
  - Average recall on Disturbed is 0.627 for transformers vs 0.617 for CNNs.
  - On Merging the order reverses: 0.916 vs 0.927.
  - Both gaps are 0.01 with one seed.

## 6. Problems encountered and deviations from the plan

**Problems**

1. **pHash duplicate rule does not hold on this file.** Hamming ≤ 2 matched 382 pairs, and the literal rule would have dropped 416 images, including 124 groups whose labels disagree. Checks:
   - None of the 382 pairs is within 30″ on the sky; the median separation is 50.5°.
   - None is pixel-similar: max pixel correlation 0.79, median 0.54.
   - Labels agree in only 25 % of the pairs.
   - Visually they are clearly different galaxies (`results/dedup_check/hash_pairs.png`). These are hash collisions between centred, similar-looking galaxies.
2. **Close sky pairs.**
   - The 6 pairs at 2–3″ are the same galaxy cut out twice with a small offset (`results/dedup_check/sky_pairs.png`); one of them has conflicting labels: #1006 Disturbed vs #12442 Unbarred Loose Spiral.
   - Most 3–30″ pairs are the same merging system centred on different components (`sky_pairs_3_30.png`).
   - As the plan prescribes, they were kept and grouped. All 116 groups land entirely in one split, so there is no leakage across splits. They are still near-duplicates within a split.
3. **Custom CNN overfit test failed with the plan's settings.** The test is 256 images, 30 epochs, batch 128, which is only 60 optimizer steps.
   - Train accuracy in eval mode reached 0.586 at 60 steps, and 0.715 with batch 32 (240 steps). The loss fell steadily in both runs.
   - ResNet-50, which shares the data, label and training-loop code, passed with 0.965.
   - A diagnostic run with batch 32 for 150 epochs (1,200 steps) reached 1.000.
   - Conclusion: the first two failures were a step-budget issue, not a bug. The full custom CNN run used the plan's settings unchanged.
4. **One blank image.** #11475 (Unbarred Tight Spiral, train split) is constant (all pixels = 32).
   - A scan of all 17,675 images found no other image with per-image pixel std < 2 or with one value covering more than 50 % of the pixels.
   - The 0.1th percentile of per-image std is 13.7.
   - It was kept for this run; I recommend dropping it in the final run.
5. **Infrastructure.**
   - The Zenodo download ran at about 0.8 MB/s, so I switched to 12 parallel HTTP range requests and verified the md5.
   - On the GPU queue, the free A100 slots had only 4 free CPU cores, and the H100 slots were held for higher-priority partitions.
   - The `kamiak` partition is preemptible, so every deep run checkpointed each epoch. No run was preempted (0 restarts).
6. **Library warning.** scikit-learn 1.9 warns that `SVC(probability=True)` is deprecated (removal in 1.11). It still works here.

**Deviations (all recorded in `PROGRESS.md`)**

1. **Duplicate rule:** a hash match (Hamming ≤ 2) counts as the same object only if the pair is also < 30″ apart on the sky (`dedup_split.py --hash-rule require-sky`). Result: 0 images dropped instead of 416. The literal-rule counts are kept in `dup_report.json`.
2. **ViT-Small normalisation:** mean/std 0.5/0.5, the values `vit_small_patch16_224.augreg_in1k` was pretrained with, instead of ImageNet mean/std. The other pretrained models use ImageNet mean/std as planned.
3. **CPUs per GPU job:** 4 CPU cores and 4 DataLoader workers instead of 8, so the jobs fit on the free A100 node.
4. **GPU augmentation:** augmentation runs batched on the GPU (`affine_grid`/`grid_sample` + flips + antialiased resize) instead of torchvision CPU transforms. The operations are the same. Rotation uses bilinear interpolation (torchvision's default would be nearest) with zero fill.
5. **Extra overfit diagnostic for the custom CNN:** batch 32 and 150 epochs. The full custom CNN run waited until it passed.
6. **SVM probabilities:** `probability=True` only in the final refit. During CV it was off, which does not change model selection because `predict()` uses the decision function either way.
7. **XGBoost refit:** the number of trees came from early stopping on a stratified 10 % holdout of train (209 rounds). The final model was then refit on the full training split with that number of trees.
8. **Choices where the plan was silent:**
   - Optimiser: no weight decay on bias, norm and position-embedding parameters (timm default).
   - Segmentation: 8-connected components.
   - Noise estimate when the corner MAD is 0: corner std, then one grey level (1 image).
   - HOG rotation fill: the background level.
   - Colour differences: computed from raw channel means.
   - Missing feature values: median imputation (1 image).
9. **F3 redshift axis:** cut at 0.35. The 7 outliers up to 1.44 are stated in the figure.

The test split (2,650 images) was saved and never evaluated. `evaluate.py` refuses `--split test` without `--final`.

## 7. Figures (`figures/`)

- **`class_distribution.png` (F1):** images per class after the duplicate check, stacked by split.
  - Round Smooth (2,640) and Unbarred Loose Spiral (2,600) are the largest classes; Cigar-Shaped Smooth (333) is the smallest, a 7.9× imbalance.
  - The grouped split keeps val and test per-class counts within 1 image of each other.
- **`sample_grid.png` (F2):** 8 random training images per class.
  - Classes differ mainly in overall shape (round, elongated, edge-on) and inner structure (bars, arm winding).
  - Many cutouts contain foreground stars and neighbouring galaxies, and the Disturbed examples look very heterogeneous.
- **`metadata_by_class.png` (F3):** redshift and pixel scale per class.
  - Median redshift ranges from 0.035 (Edge-on without Bulge) to 0.093 (Round Smooth).
  - Pixel scale is 0.262″/px for 95.4 % of images and 0.524″/px for 4.6 %; the 0.524 share runs from 0.6 % (Cigar-Shaped) to 10.3 % (Barred Spiral).
- **`gini_m20.png` (F4):** Gini vs M20 on the training split, one panel per class.
  - Merging stands out at high M20 (median −1.10).
  - The smooth classes form a compact cluster.
  - Spiral, Disturbed and edge-on classes overlap heavily.
- **`feature_boxplots.png` (F5):** concentration, asymmetry and axis ratio per class.
  - q separates Round Smooth (median 0.91) from Cigar-Shaped (0.43) and edge-on discs (0.23 / 0.32).
  - A is highest for Merging (0.20) and Disturbed (0.14).
  - C is highest for the edge-on classes (2.83 / 2.63).
- **`feature_importance.png` (F6):** top-20 permutation importances of XGBoost on the validation split. Axis ratio, HOG-PC1, M20 and asymmetry lead.
- **`model_comparison.png` (F7):** macro F1 and accuracy per model, grouped by family. Dashed lines mark the majority baseline.
- **`per_class_recall.png` (F8):** per-class recall of the four representative models, with Disturbed and Merging highlighted.
- **`confusion_best.png` (F9):** row-normalised confusion matrix of ConvNeXt-Tiny.
- **`learning_curves.png` (F10):** training vs validation macro F1 per epoch for the six deep runs.
- **`gradcam_examples.png` (F11):** ResNet-50 Grad-CAM (last stage) and ViT-Small last-layer CLS attention on 2 Merging and 2 Disturbed validation galaxies.
  - ResNet-50 is wrong on #2599 and #528; ViT-Small is wrong on #528.
  - The ViT attention partly falls on background sources, so it is qualitative only.
- **`check_augment.png` (sanity):** 16 augmented training images. Galaxies stay centred (median flux-centroid offset 4.6 px) and labels match the class names.

## 8. Environment

- **Cluster and GPUs:** WSU Kamiak, partition `kamiak` (preemptible), all jobs with `--exclude=sn19`. GPUs were NVIDIA A100-PCIE-40GB on nodes sn14 and sn15, driver 535.274.02 (CUDA 12.2).
- **Key packages:** Python 3.11.18, torch 2.5.1+cu121, torchvision 0.20.1+cu121, timm 1.0.31, scikit-learn 1.9.1, xgboost 3.2.0, numpy 2.4.6, scikit-image 0.26.0, ImageHash 4.3.2, grad-cam 1.5.7. The full list is in `results/env_freeze.txt`; configs are in `results/configs.json`.
- **GPU time:** 0.40 GPU-hours allocated across 9 GPU jobs, including the driver check, sanity checks and diagnostics. The training loops of the six final runs took 0.33 GPU-hours.
- **Location:** everything, including the conda env (`env/`), data and caches, lives in `/weka/data/lab/yan/zijian/575`.
