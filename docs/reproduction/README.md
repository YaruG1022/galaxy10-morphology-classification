# Galaxy10 results on the v2 split

**ConvNeXt-Tiny and Swin-Tiny finished within 0.0007 macro F1 of each other.** ConvNeXt-Tiny had the highest mean test macro F1 (0.8421). Swin-Tiny had the highest mean accuracy (86.27%) and more consistent scores across seeds. The small difference in macro F1 gives little reason to prefer one model over the other.

We used the original 2,646 test images. This rerun checks how closely the report's results can be reproduced on the same split. It gives no new evidence about generalization to a different survey.

## Comparison with the report

The report column uses the rounded values in Table 1. The change is the rerun score minus the report value. Each deep model uses the mean and sample standard deviation of three separate scores for seeds 42, 123 and 2026. Each classical model has one final fit.

| Model | Report macro F1 | Rerun macro F1 | Change | Rerun accuracy |
| --- | ---: | ---: | ---: | ---: |
| Majority class | 0.026 | 0.0260 | +0.000036 | 14.97% |
| Logistic regression | 0.610 | 0.6095 | −0.0005 | 63.83% |
| k-nearest neighbors | 0.477 | 0.4770 | −0.000041 | 52.72% |
| RBF support vector machine | 0.625 | 0.6286 | +0.0036 | 66.25% |
| Random forest | 0.623 | 0.6273 | +0.0043 | 65.23% |
| XGBoost | 0.659 | 0.6665 | +0.0075 | 69.09% |
| CNN from scratch | 0.684 | 0.6815 ± 0.0130 | −0.0025 | 70.84% |
| ResNet-50 | 0.817 | 0.8157 ± 0.0030 | −0.0013 | 83.86% |
| ConvNeXt-Tiny | 0.855 | 0.8421 ± 0.0191 | −0.0129 | 85.95% |
| ViT-Small/16 | 0.827 | 0.8241 ± 0.0047 | −0.0029 | 84.50% |
| Swin-Tiny | 0.847 | 0.8414 ± 0.0028 | −0.0056 | 86.27% |

![Test macro F1 by model and spread across seeds](figure04_macro_f1.png)

ConvNeXt-Tiny showed the largest difference from the report. Seed 42 reached its best validation score in epoch 3 and stopped after epoch 7 under the four-epoch patience rule. Its test score was 0.8201. Seeds 123 and 2026 ran for 12 epochs and scored 0.8547 and 0.8513. All three runs count toward the mean. The original report gave a sample standard deviation of 0.002, compared with 0.0191 here. The individual effects of hardware, software versions and training randomness cannot be separated from these runs.

## Which findings held up?

- **T1 passed.** ConvNeXt-Tiny exceeded the targets of 85% accuracy and 0.80 macro F1.
- **T2 passed.** Its macro F1 exceeded XGBoost's by 0.1756, above the 0.10 target. The CNN trained from scratch gained 0.0150 over XGBoost. The move from the scratch model to ConvNeXt-Tiny added 0.1605. Differences in architecture and initialization both contribute to this comparison.
- **T3 fell short.** ConvNeXt-Tiny averaged 0.5864 recall on 162 Disturbed galaxies, just below the 0.60 target. The report also measured 0.586. The ranking on this class changed. Swin-Tiny scored 0.5638 here, down from 0.599 in the report.
- **H1 lacked support.** The two transformers averaged 0.5412 recall on Disturbed and 0.8714 on Merging. The two pretrained CNNs averaged 0.5689 and 0.8889. The [descriptive rule](../FINAL_EVALUATION_PROTOCOL.md#fixed-comparisons-and-discrepancies) reconstructs the comparison from Table 2 because the original amendments were unavailable. It provides no significance test.
- **Shared errors remained common.** All ten models missed 96 of 2,646 images (3.63%), including 31 Disturbed galaxies and 53 spirals. The report counted 98 shared errors. This comparison uses seed 42 for the five networks and excludes the majority baseline.

## Depth-matched metadata comparison

At depth 4, adding redshift and pixel scale raised XGBoost's five-fold mean macro F1 from 0.6604 to 0.6703. On validation it rose from 0.6658 to 0.6799, a gain of 0.0141. The report gave a validation gain of 0.013. The main image-only model used depth 6 because it scored higher in cross-validation.

The two depth-4 cross-validation scores and the metadata validation run came from the original sweep. We filled in the image-only depth-4 validation score after the main evaluation. The separate comparison reads training and validation rows only. It leaves the main choices and test predictions unchanged. Run `python compare_metadata_v2.py` after classical training to generate the [matched results](metadata_comparison.json).

## How to verify the run

Run `python reproduce_results.py` from the repository root after installing [the plotting dependencies](../../requirements-reproduction.txt). The [reproduction package](../../reproduction/README.md) includes all 42 prediction files, 15 training histories and 15 validation records. The script checks the inputs before regenerating both sets of tables and figures. Results go to `runs/reproduced_v2/`.

The [frozen protocol](../FINAL_EVALUATION_PROTOCOL.md) records the main evaluation. The [current training instructions](../../README.md#reproduce-the-ten-model-comparison) also include the separate depth-4 control described above. The code starts from main `6df01b6` and uses the v2 split from `e85fd96`. The local run used an RTX 4060 Laptop GPU, Python 3.12.4, PyTorch 2.8.0 and timm 1.0.19. The original cluster used an A100, Python 3.11, PyTorch 2.5.1 and timm 1.0.31.

Training ran on December 16–17, 2026, Pacific time. All 15 best checkpoints and seven classical settings reproduced their validation class predictions exactly. The evaluation then scored six classical settings including the baseline and 15 network runs once each. The metadata model stayed out of testing. A separate calculation checked the 55,566 test predictions against the original row IDs and recomputed the class statistics, accuracy, macro F1, balanced accuracy and one-vs-rest area under the ROC curve.

| Evidence | Files |
| --- | --- |
| Scores and differences | [Table 1](table1.csv), [individual runs](individual_runs.csv), [test comparison](comparison_to_report.csv), [validation comparison](validation_comparison.csv) |
| Recall and confusion | [Class scores](per_class.csv), [recall heatmap](figure05_recall.png), [confusion matrices](figure06_confusion.png) |
| Model selection | [Classical settings](selection.json), [metadata validation](validation_metadata.json), [epoch history](epochs.csv), [learning curves](figure07_learning_curves.png), [timings and parameters](costs.csv) |
| H1 and shared errors | [Table 2](table2_h1.csv), [recall by seed](figure08_h1.png), [Jaccard matrix](jaccard.csv), [overlap heatmap](figure10_overlap.png) |
| Reproducibility | [Input hashes, environments and validation checks](run_record.json), [targets and prediction hashes](summary.json) |

For a newly trained and evaluated model suite, `python make_report_figures.py --split test` reads the local predictions under `runs/`. The [separate 40-epoch study](../FINAL_EVALUATION_PROTOCOL.md#optional-training-budget-experiment) has training and plotting commands. We did not run that study, so this record has no Figure 9 or measured 40-epoch scores.
