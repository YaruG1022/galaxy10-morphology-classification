# Galaxy10 DECaLS independent reproduction

This document specifies the local rerun of the final report and slides. The original cluster jobs, trained weights, per-image predictions, and protocol amendments were unavailable. The original project already reported results on these same test images. This run measures reproducibility on a known benchmark. It cannot provide an independent estimate on new galaxies.

## Fixed inputs

- Start from main `6df01b6`. Use the v2 split files and preparation code from `e85fd96` and the training implementation from `b88d590`. The unrelated midpoint experiment uses a different split.
- Check the original Galaxy10 file (MD5 `a920094d5e470e3705f4691c0d6dff54`) and verify all v2 index hashes. Preserve zero-based HDF5 row IDs. Of 17,675 images, 17,655 remain after exclusions. Use 12,359 for training, 2,650 for validation and 2,646 for test. Group the 114 neighbor links into 112 multi-image groups. Verify that no group spans partitions or crosses a training fold.
- Original exploratory plots use v1 training rows except the full retained class count. Reuse only the image-level raw descriptors across splits. Refit every learned transform in each v2 training fold. Keep the v1 preprocessor and network checkpoints out of all fits.
- Use the reported 12-epoch comparison for the main test. The separate 40-epoch study is validation-only. No stop, restart, model choice, grid change or seed selection is based on test performance.

## Model selection

The classical models use five stratified group folds, shuffled with seed 42. Maximize unweighted mean fold macro F1. Ties go to the first candidate in the grid. Fit the 54 scalar descriptors with median imputation and scaling. Standardize the 1,764 HOG descriptors, use randomized PCA with 64 components and seed 42, and standardize the 64 outputs. Share the same fold-specific transforms across candidates. Limit numerical libraries to one thread per fold.

| Model | Fixed settings | Candidates |
| --- | --- | --- |
| Majority | Most frequent training label | None |
| Logistic regression | Balanced classes, up to 2,000 iterations | C = 0.01, 0.1, 1, 10 |
| Nearest neighbors | Euclidean distance | 5, 15, 31 neighbors, uniform or distance weights |
| RBF SVM | Balanced classes, probability estimates | C = 1 or 10 |
| Random forest | 500 trees, balanced subsample weights as in report §13 | Unlimited depth or 20, minimum leaf size 1 or 3 |
| XGBoost | 400 trees, rate 0.1, row and column fractions 0.8, histogram splits, balanced training weights | Depth 4 or 6 |

Use the largest predicted probability for classification, including the SVM. Refit on all training rows after selection. The separate depth-4 XGBoost validation study adds redshift and pixel scale. It treats nonpositive and nonfinite values as missing, then fits median imputation and scaling inside each training fold. The report does not specify that detail. Neither field enters any main model.

For each of the five image models use seeds 42, 123 and 2026. Resize to 224 × 224 with Pillow bilinear resampling. Random horizontal and vertical flips and transposition sample the eight symmetries of a square during training only. Use inverse-frequency weighted cross-entropy, batch size 32, AdamW with weight decay 0.01, cosine decay, and mixed precision on CUDA. Retry nonfinite validation logits at full precision. Retain the highest validation macro F1, preferring the first epoch in ties. Stop after four consecutive epochs without an improvement.

| Model | Initialization | Learning rate |
| --- | --- | ---: |
| Five-block CNN | Random weights, v2 training channel statistics | 0.001 |
| ResNet-50 | `resnet50.a1_in1k` | 0.0002 |
| ConvNeXt-Tiny | `convnext_tiny.fb_in1k` | 0.0002 |
| ViT-Small/16 | `vit_small_patch16_224.augreg_in1k` | 0.0002 |
| Swin-Tiny | `swin_tiny_patch4_window7_224.ms_in1k` | 0.0002 |

Fine-tune the entire pretrained network with the normalization specified by its weights. Retain run histories, configuration, environments, parameter counts and the selected checkpoints locally. The original used Kamiak A100 hardware, Python 3.11, PyTorch 2.5.1 and timm 1.0.31. The reproduction uses a laptop RTX 4060, Python 3.12.4, PyTorch 2.8.0+cu128 and timm 1.0.19. Expect numerical differences. Raw runtimes across these devices are not comparable.

## Validation and one test pass

1. Refit each classical configuration on training rows and compare validation macro F1 with the stored score. Require an absolute difference at most 0.01. Repeat that check before test scoring.
2. Reload each of the 15 best checkpoints without downloading new weights. Require validation class agreement of at least 0.9992 and maximum absolute probability difference at most 0.004, with matching rows and targets. These are local acceptance thresholds derived from the reproducibility observations in report §15.
3. `finalize_v2.py` checks both gates, generates the validation report and records hashes in `runs/report_v2/frozen_inputs.json`. Evaluation is opt-in via `--confirm-test`. Each evaluator records its attempt, checks the recorded artifacts and blocks an overwrite. Keep an interrupted attempt for inspection. Use saved prediction files for all later summaries.
4. Check 21 prediction files for each split, including the baseline. Verify row IDs, labels and normalized class probabilities. Score accuracy, balanced accuracy, macro F1, per-class precision, recall and F1, and macro one-vs-rest ROC AUC. Omit the baseline AUC as in Table 1. For deep models average the three runs' scores and report sample standard deviation (denominator 2). Pool three confusion matrices for the ConvNeXt panel. Use seed 42 for deep models in the ten-model error overlap analysis.

## Fixed comparisons and discrepancies

Use the same named models as the report for the targets. T1 checks whether ConvNeXt-Tiny reaches accuracy 0.85 and macro F1 0.80. T2 checks whether it improves macro F1 by at least 0.10 over XGBoost. T3 checks whether all ten mean recalls reach 0.60. Compute differences before rounding. Use the report's Table 1 and slide 7 value of 0.684 for the scratch CNN as the historical reference. The original Figure 4 shows 0.683. Neither value is used for training.

For H1, compare the mean recall of the two transformers with the mean recall of the two pretrained CNNs for Disturbed and Merging. For each class, use the largest sample standard deviation among the four pretrained models as the variation threshold, inferred from Table 2. Support H1 only if both positive gaps exceed their respective thresholds. This is a descriptive reconstruction. The original pair-specific amendment was unavailable, so we report model-level means and deviations without inventing a paired significance rule.

## Commands

From the project root, prepare the [data and raw features](../README.md#run-locally) with Python 3.12. Install the PyTorch build suited to the machine before the other dependencies. The following sequence assumes one environment. For a separate GPU environment use its Python executable for `run_deep_suite.py` and pass its path via `--deep-python` to `finalize_v2.py`.

```shell
python -m pip install -r requirements-final.txt
python validate_data_v2.py --output runs/data_v2/validation_report.json
python train_classical_v2.py --jobs 4
python run_deep_suite.py --device cuda
python finalize_v2.py --confirm-test
```

Omit `--confirm-test` to stop after validation. The training commands reuse matching completed runs and resume partial training from the last saved epoch or completed fold. Inspect `runs/classical_v2/selection.json` for all selected settings and `runs/classical_v2/xgboost_metadata/validation_metrics.json` for the metadata comparison. Results, per-class tables, and figures are in `runs/report_v2/validation/` and `runs/report_v2/test/`. To rebuild tables or charts from saved predictions without running inference:

```shell
python make_report_figures.py
python make_report_figures.py --split test
```

### Optional training-budget experiment

Run this separately after the main study. These commands never request test inference.

```shell
python run_deep_suite.py --epochs 40 --patience 0 --output-dir runs/deep_v2_40
python make_report_figures.py --include-40 --output-dir runs/budget_study
```

The 40-epoch schedule starts from a fresh initialization. Figure 9 compares the best validation score from the 12-epoch run, the 40-epoch run and a patience-four replay of the latter. The replay stops at the first four epochs without improvement, preserving the 40-epoch learning-rate schedule. It is a counterfactual along the same trajectory. To measure independent early-stopping runs and their wall time separately, use `python run_deep_suite.py --epochs 40 --patience 4 --output-dir runs/deep_v2_40_early`. The replay never reads that separate directory.
