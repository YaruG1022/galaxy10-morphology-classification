# Experiment plan

Local data preparation v1 and training-only data-level exploration are complete; see [DATA.md](DATA.md), [the EDA record](eda/README.md), and `metadata/data_v1/summary.json`. Data v2 repairs the v1 split so that neighboring galaxies appearing in each other's cutouts stay in one partition; see `metadata/data_v2/summary.json`. Handcrafted feature extraction, training-only preprocessing and handcrafted-feature UMAP are also complete; see [the feature record](features/README.md). The [final evaluation protocol](FINAL_EVALUATION_PROTOCOL.md) records the settings used for the local rerun.

## Fair comparison and leakage control

- All ten models must use the frozen v2 original-row indices in `metadata/data_v2/`: 12,359 train / 2,650 validation / 2,646 test, approximately 70/15/15. Data v1 is kept for provenance.
- Split seed is fixed at 42, before any model evaluation. The split must not be changed to improve results. Data v2 changed only the assignments needed to keep neighbor groups together, by a fixed rule and seed, without reference to any model result.
- Keep the held-out test partition closed until the model choices and comparison procedure are frozen.
- Fit feature scaling and principal component analysis (PCA) on training data only. During cross-validation, fit these steps within each training fold.
- Apply augmentation to deep-model training data only.
- Exclude redshift and pixel scale from the main comparison; assess metadata separately.
- Record each run's data version, split identifier, seed, configuration, software environment, and commit.

## Feature plan

Color statistics and band differences in the center and outskirts; concentration, asymmetry, and smoothness; Gini coefficient and M20; image-moment shape measures; and histogram of oriented gradients (HOG) on downsampled grayscale images with PCA reduction.

Feature v1 definitions are fixed in `configs/features_v1.json` and documented in `docs/features/README.md`: 54 scalar/quality descriptors, 1,764 HOG values, and 64 retained HOG PCA components, yielding 118 processed inputs. Morphology and color descriptors are explicitly display-composite proxies, not calibrated astronomical measurements. The count of 64 was fixed before observing explained variance. The exported preprocessing instance fits only the 12,359 training rows; the classical search refits the preprocessing inside each training fold.

## Classical models

Multinomial logistic regression, k-nearest neighbors, a support vector machine with a radial basis function kernel, random forest, and XGBoost. Tune with five-fold stratified group cross-validation on the training partition. Use class balancing where the model supports it; document alternatives for models without a class-weight option.

## Deep models

- Scratch model: custom CNN with five convolutional blocks.
- Pretrained CNNs: ResNet-50 and ConvNeXt-Tiny.
- Pretrained transformers: ViT-Small/16 and Swin-Tiny.
- Input resolution: 224 x 224, resized from 256 x 256.
- Training: AdamW, cosine learning-rate schedule, class-weighted cross-entropy, early stopping on validation macro F1, and mixed precision.
- Training augmentation samples the eight symmetries of a square via transposition and horizontal and vertical flips.
- Scratch normalization uses training-set channel statistics. Pretrained normalization must match the selected pretrained weights; the proposal expects ImageNet normalization.
- The training seeds are 42, 123, and 2026. See the protocol for weight identifiers and training budgets.

The approximate model-size pairings in the proposal are ResNet-50 versus ViT-Small/16 and ConvNeXt-Tiny versus Swin-Tiny. Size matching alone does not isolate architecture: record differences in pretraining and training recipes when interpreting the comparison.

## Evaluation

Primary metric: macro F1.

Also report accuracy, balanced accuracy, per-class precision/recall/F1, normalized confusion matrices, macro one-vs-rest receiver operating characteristic area under the curve (ROC-AUC), trainable parameters, and training time. Document how valid probabilities or decision scores are obtained for each model.

Report deep-model means and standard deviations over three seeds. Class balance, training-image grids/averages, pixel distributions and metadata context are complete in `docs/eda/`. Training-only, unsupervised uniform manifold approximation and projection (UMAP) of handcrafted features is complete in `docs/features/`. The reporting script produces learning curves, per-class recall, confusion matrices and error overlaps. Pretrained-feature UMAP, saliency maps and the gallery are outside this rerun.

### Hypothesis H1

The proposal predicts higher transformer recall for Disturbed and Merging galaxies than for the pretrained CNNs. Report the class-level results and run variation whichever direction the comparison takes. Use the global-attention ViT and local-window Swin results to examine the hypothesis.

The protocol defines a descriptive comparison against run-to-run variation before test evaluation.

### Proposed success targets

- Best fine-tuned model: accuracy at least 0.85 and macro F1 at least 0.80.
- Best deep model: macro F1 at least 0.10 above the best hand-crafted-feature model.
- Best model: recall at least 0.60 for every class.
- Report and explain H1 results with means and standard deviations.
- Every reported number can be reproduced from recorded data, split, configuration, seeds, and code.

These are targets, not promised or observed results.

## Contingencies from the proposal

| Trigger | Planned response |
| --- | --- |
| Best fine-tuned model below 0.75 accuracy or 0.70 macro F1 | Inspect label alignment, normalization, and augmentation; revisit learning rate, epochs, resolution, and gradual unfreezing |
| Deep models do not beat classical features | Inspect small-subset fitting, learning curves, and augmented images before interpreting the result |
| Any class recall below 0.40 | Consider focal loss, oversampling, or targeted augmentation; document remaining limitations |
| Seed variation exceeds between-model differences | Consider five seeds and report an inconclusive comparison when warranted |
| Compute limits | Consider smaller models and shorter runs; any switch to Galaxy MNIST requires an explicit scope decision |
| Duplicate leakage across partitions | Remove duplicates, replace the split, and repeat affected experiments |

## Reproduction

Use the [72 archived files](../reproduction/README.md) to reproduce the December 16–17 scores and figures without training. See the [comparison with the report](reproduction/README.md) for the measured differences from the December 7 study.

The [evaluation protocol](FINAL_EVALUATION_PROTOCOL.md) is the frozen record of the main evaluation. The [current training instructions](../README.md#reproduce-the-ten-model-comparison) include one additional validation step. After classical training, run `python compare_metadata_v2.py` to compare the image-only and metadata models at the same tree depth of 4. This step uses no test predictions.
