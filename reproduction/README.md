# Rebuild the December Galaxy10 results

The [December 16–17 comparison](../docs/reproduction/README.md) used the same v2 split as the December 7 Kamiak experiment in the report and slides. This package reproduces the later run from its saved predictions. The original cluster predictions and 40-epoch histories were unavailable.

## Rebuild without training

From the repository root, use Python 3.12 in a fresh environment.

```shell
python -m pip install -r requirements-reproduction.txt
python reproduce_results.py
```

After installation the command runs offline on a CPU. It needs no raw images, pretrained weights, PyTorch or GPU. It verifies the 72 input files against [SHA256SUMS](SHA256SUMS), matches row IDs and labels to [data v2](../metadata/data_v2/summary.json) and recomputes scores from class probabilities. It never runs a model or opens a checkpoint.

The command writes 15 files per split under `runs/reproduced_v2/validation/` and `runs/reproduced_v2/test/`. It leaves the archived inputs, training outputs and [published tables](../docs/reproduction/) untouched. Running it again refreshes the rebuilt files.

| Output | What to check |
| --- | --- |
| `test/table1.csv` | Accuracy, macro F1, balanced accuracy, ROC AUC and validation macro F1 |
| `test/individual_runs.csv`, `test/per_class.csv` | Scores for each run and class |
| `test/table2_h1.csv`, `test/jaccard.csv` | Recall comparisons and error overlap |
| `test/shared_errors.csv` | Original image IDs that all ten models classified correctly or missed |
| `test/costs.csv` | Parameter counts and compute times from the rerun |
| `comparison_to_report.csv` in each split | Measured values and differences from the report's rounded Table 1 |
| `summary.json` in each split | Input hashes, targets and error counts |
| Figures 4–8 and 10 | Six plots per split, including the same training curves in both folders |

The checks cover seven test tables, the validation comparison and selected test summary fields. Numeric table cells may differ by up to `1e-12`. Fonts and image encoders can affect the exact bytes of plots. The recorded test mean macro F1 is 0.8421 for ConvNeXt-Tiny and 0.8414 for Swin-Tiny. All ten models missed 96 test images.

## What the package contains

| Directory | Files per run | Total |
| --- | --- | ---: |
| [Classical models and majority baseline](inputs/classical_v2/) | Validation and test predictions for six classifiers | 12 |
| [Five image networks](inputs/deep_v2/) | Validation and test predictions, training history and validation metrics for each of 15 runs | 60 |

The 42 prediction files contain 2,650 validation rows or 2,646 test rows each. Their hashes match the [test summary](../docs/reproduction/summary.json). The 30 JSON records preserve the training histories and selected epochs checked before evaluation. Keep the original file bytes, including line endings. To verify the archive on a system with GNU Coreutils, run `sha256sum -c SHA256SUMS` inside this directory.

## Training and separate studies

For a new experiment follow the [training instructions](../README.md#run-locally). The [frozen evaluation protocol](../docs/FINAL_EVALUATION_PROTOCOL.md) records the commands and decision rules at the time of the main test. Its checksum is preserved in the [run record](../docs/reproduction/run_record.json).

For the separate depth-4 metadata comparison, run `python compare_metadata_v2.py` after `python train_classical_v2.py --jobs 4` in the full training environment. The comparison uses training and validation data only and writes `runs/metadata_v2/comparison.json`. The [matched scores](../docs/reproduction/metadata_comparison.json) are already available. This additional control was completed after the main evaluation.

Figure 9 requires the [optional 40-epoch study](../docs/FINAL_EVALUATION_PROTOCOL.md#optional-training-budget-experiment). The local rerun used a maximum of 12 epochs. Neither new training nor the optional study is part of `reproduce_results.py`.
