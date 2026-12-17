# Galaxy Morphology Classification

[中文](README.zh-CN.md)

Use the ten-class Galaxy10 DECaLS image dataset to compare classical classifiers on handcrafted features, a convolutional neural network (CNN) trained from scratch, and pretrained CNNs and vision transformers.

The independent reproduction uses the frozen [v2 split](metadata/data_v2/summary.json), five classical models, five image networks and a majority baseline. The [evaluation protocol](docs/FINAL_EVALUATION_PROTOCOL.md) describes the fixed settings and differences from the original cluster run. Previous v1 runs remain separate.

The [December rerun](docs/reproduction/README.md) compares the scores with the report. ConvNeXt-Tiny led on test macro F1 (0.8421), just ahead of Swin-Tiny (0.8414). Swin-Tiny had the highest accuracy (86.27%).

## Rebuild the results without training

Use Python 3.12 from the repository root. These commands verify the [72 archived inputs](reproduction/README.md) and regenerate the December 16–17 validation and test tables and plots. Once the dependencies are installed, the process runs offline without a GPU or a dataset download.

```shell
python -m pip install -r requirements-reproduction.txt
python reproduce_results.py
```

Open `runs/reproduced_v2/test/table1.csv` for the main scores. The script checks eight tables and key test summary fields against the [published rerun](docs/reproduction/). The report and presentation describe the earlier December 7 Kamiak run. They use the same split. Scores and compute times differ between runs. Figure 9 requires separate 40-epoch training.

## Research questions

- How does classification performance change from classical models on handcrafted features to a scratch CNN and fine-tuned pretrained models?
- Do vision transformers achieve higher recall on Disturbed and Merging galaxies than comparably sized CNNs?
- Which classes and images confuse different model families?
- Can class-weighted training improve minority-class performance?

## Model comparison

| Family | Models |
| --- | --- |
| Handcrafted features | Multinomial logistic regression; k-nearest neighbors (kNN); radial basis function support vector machine (RBF SVM); random forest; Extreme Gradient Boosting (XGBoost) |
| CNN trained from scratch | Custom network with five convolutional blocks |
| Pretrained CNNs | ResNet-50; ConvNeXt-Tiny |
| Pretrained vision transformers | ViT-Small/16; Swin-Tiny |

A majority-class baseline always predicts the largest class. It is an additional sanity check and is excluded from the ten-model count.

## Data and features

### 1. Data preparation

Checked the source checksum, image dimensions, data types, and class labels; screened for unusable images and duplicates; and recorded exclusion reasons.

Excluded 20 images: one constant image, 17 redundant cutouts, and two overlapping cutouts with conflicting class labels. The retained dataset contains 17,655 images. The raw file is unchanged, and exclusions are recorded in the sample manifest. Duplicate screening has documented limits and cannot guarantee that every duplicate has been removed.

All models must use the same frozen split. The current version is data v2:

| Partition | Images | Original-row index file |
| --- | ---: | --- |
| Training | 12,359 | [train_indices.json](metadata/data_v2/train_indices.json) |
| Validation | 2,650 | [validation_indices.json](metadata/data_v2/validation_indices.json) |
| Test | 2,646 | [test_indices.json](metadata/data_v2/test_indices.json) |

The proportions are approximately 70/15/15, with random seed 42. These files contain zero-based row indices into the unchanged raw file. Images are read from that single file rather than copied into three image folders.

Data v2 repairs the v1 split without changing the exclusions or any per-class count. Neighboring galaxies, mostly members of the same merging system, appear in each other's cutouts, and v1 placed 47 such groups in more than one partition. Data v2 keeps each group in one partition and changes 87 of the 17,655 assignments: validation and test each exchange about 1% of their images (23 and 24), and training exchanges 40. Data v1 stays unchanged for provenance. The EDA and feature modules below were computed on the v1 training rows, so refit training-only preprocessing on the v2 training rows before modeling.

See [the data record](docs/DATA.md) for details and [sample_manifest.csv](metadata/data_v2/sample_manifest.csv) for each image's inclusion, exclusion, and partition assignment.

### 2. Exploratory data analysis

Produced seven figures covering class counts, image examples, class-average images, stored-pixel intensity, stored-channel differences, redshift, and pixel scale. All image-derived statistics and gallery selections use training images only; full retained class counts come from the frozen sample manifest. Four examples per class were selected using a fixed random seed.

The largest class contains 2,640 images and the smallest 333, a ratio of about 7.93:1. Overall accuracy can therefore hide poor minority-class performance. Neighboring sources, background, and differences in target size can also affect whole-image statistics.

These figures describe the data and do not establish classification performance. See [the exploratory record](docs/eda/README.md) and the executed walkthrough in [01_exploration.ipynb](notebooks/01_exploration.ipynb).

### 3. Handcrafted feature engineering

Extracted stored-channel statistics, morphology proxies, shape descriptors, quality flags, and Histogram of Oriented Gradients (HOG) from all 17,655 retained images.

Each image has 54 scalar/quality descriptors and 1,764 raw texture features. Imputation, standardization, and Principal Component Analysis (PCA) learn their parameters from training rows only. PCA reduces the texture block to 64 components, giving 118 processed inputs per image.

- Class labels, original row indices, redshift, pixel scale, and sky coordinates are excluded from input features.
- Training rows have zero undefined scalar entries; 2,082 target masks touch the fixed detection boundary, or 16.85% of training images.
- The fixed 64 principal components retain 42.03% of standardized training texture variance. The v2 comparisons keep this count fixed and refit the transformation in each training fold.
- Morphology proxies are derived from display composites, not calibrated astronomical measurements.
- Uniform Manifold Approximation and Projection (UMAP) of training features is used only to inspect a two-dimensional distribution. Labels do not enter fitting, and the projection is not evidence of classification performance. Pretrained-representation UMAP remains pending.

See [the feature record](docs/features/README.md), [fixed configuration](configs/features_v1.json), and [02_handcrafted_features.ipynb](notebooks/02_handcrafted_features.ipynb).

## Evaluation rules

Use macro F1 as the primary metric. The classical search fits fresh preprocessing inside each of five stratified group folds using only raw descriptors. The networks use seeds 42, 123 and 2026. Model selection uses training and validation only. The original project has already seen the test results, so this rerun measures reproducibility on the same images.

## Run locally

For a new training run, use Python 3.12 in a fresh environment. Download `Galaxy10_DECals_NoDuplicated.h5` from [Zenodo](https://zenodo.org/records/10845026) and place it under `data/raw/`. Run the following commands from the repository root. To check the archived scores, use the [short procedure above](#rebuild-the-results-without-training).

Check the raw file and saved split:

```powershell
python -m pip install -r requirements-data.txt
python check_data.py
python validate_data_preparation.py
python validate_data_v2.py --output runs/data_v2/validation_report.json
```

`check_data.py` audits the unchanged raw file and will still report its recorded issues. `validate_data_preparation.py` checks cleaning records, the source checksum, and the frozen split, including complete/disjoint membership and separation of known duplicate candidates. `validate_data_v2.py` recomputes the neighbor links independently and checks the v2 split: unchanged exclusions and per-class counts, no linked group across partitions, every change from v1 recorded, and reproduction from v1 and the seed.

Rebuild exploratory analysis:

```powershell
python -m pip install -r requirements-eda.txt
python eda.py
python validate_eda.py
```

Extract and check handcrafted features:

```powershell
python -m pip install -r requirements-features.txt
python build_features.py
python validate_features.py
```

### Reproduce the ten-model comparison

After preparing the raw features, install the CUDA-enabled PyTorch 2.8.0 and torchvision 0.23.0 builds for your device. The initial training needs the four pretrained weight files or access to download them. The commands below stop after validation. They include the depth-4 metadata control added after the [frozen protocol](docs/FINAL_EVALUATION_PROTOCOL.md). The command `python compare_metadata_v2.py` writes `runs/metadata_v2/comparison.json` using training and validation data only.

```shell
python -m pip install -r requirements-final.txt
python train_classical_v2.py --jobs 4
python compare_metadata_v2.py
python run_deep_suite.py --device cuda
python finalize_v2.py
```

To permit one test pass after both validation checks succeed, run `python finalize_v2.py --confirm-test`. Use `python make_report_figures.py --split test` to regenerate the comparison from saved predictions. See the [protocol](docs/FINAL_EVALUATION_PROTOCOL.md) for the separate 40-epoch study and machines with two Python environments.

Run the existing test cases:

```powershell
python -m unittest discover -s tests -v
```

The full test suite uses the training dependencies. Feature extraction processes every retained image and runtime depends on the machine.

`prepare_data.py` rebuilds screening and preparation and refuses to overwrite a completed frozen version. To review again, use new output/cache directories, run `--scan-only`, record review decisions, and then run `--finalize`; see [the data record](docs/DATA.md). `prepare_split_v2.py` derives data v2 from data v1 and also refuses to overwrite a frozen version.

## File locations

| Path | Contents |
| --- | --- |
| [reproduction/inputs/](reproduction/inputs/) | 42 saved predictions and 30 training records for the December rerun |
| [docs/reproduction/](docs/reproduction/) | Verified scores, report comparisons and figures |
| `runs/reproduced_v2/` | Local tables and plots rebuilt from the 72 saved files |
| `data/raw/` | Raw image file, kept locally |
| `runs/classical_v2/` | Grouped folds, selected parameters, validation and test predictions |
| `runs/deep_v2/` | Model and seed directories, checkpoints, learning curves, predictions |
| `runs/report_v2/` | Frozen inputs, metrics, comparison to the report and figures |
| `metadata/data_v1/` | Original frozen split, sample manifest, cleaning decisions, and validation records; kept for provenance |
| `metadata/data_v2/` | Current frozen split (v1 with neighbor groups kept together), sample manifest, neighbor pairs, changes from v1, and validation records |
| `data/processed/preparation_v1/` | Local thumbnail cache and visual review sheets |
| `docs/eda/` | Exploratory figures, aggregate tables, and interpretations |
| `data/processed/eda_v1/` | Local per-image diagnostics and cached arrays |
| `docs/features/` | Feature methods, diagnostic figures, and limitations |
| `metadata/features_v1/` | Feature definitions, configuration, fit indices, and validation records |
| `data/processed/features_v1/` | Local feature matrices and fitted preprocessor |
| `notebooks/` | Executed notebooks |
| [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) | Planned methods, metrics, targets, and open decisions |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Remaining stages and planned responsibilities |
| [docs/ENVIRONMENT_PLAN.md](docs/ENVIRONMENT_PLAN.md) | Environment and compute plans |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Collaboration and experiment-recording conventions |
| [.github/ISSUE_TEMPLATE](.github/ISSUE_TEMPLATE) | Task and experiment templates |
| [.gitignore](.gitignore) | Exclusions for local environments, secrets, datasets, model artifacts, and `AGENTS.md` |

Under `metadata/data_v1/`, `review_decisions.json` records exclusions and review provenance; `summary.json` records counts, seed, file hashes, and screening limits. Under `metadata/data_v2/`, `neighbor_pairs.csv` lists the 114 linked pairs and `changes_from_v1.csv` the 87 changed assignments with their reasons.

Under `data/processed/features_v1/`, `raw_features.npz` contains raw descriptors; `train_features.npz`, `validation_features.npz`, and `test_features.npz` contain the processed 118-feature rows for each partition. Labels and original row indices are stored separately from the input array `X`. The scalar feature table's `original_index`, `label`, and `split` columns are also metadata, not model inputs.

Raw data, large matrices, and local environments are excluded by `.gitignore` and are not uploaded with the code. Small configurations, records, and curated figures are kept in version control.

## Team responsibilities

The project plan assigned the following responsibilities.

- **Yaru Gao:** data acquisition, cleaning, duplicate checks, shared split, exploratory analysis, and handcrafted features.
- **Zhongyan Zhang:** classical models, hyperparameter tuning, and shared evaluation.
- **Zijian Zhang:** deep models, compute jobs, and interpretability analysis.
- **All members:** error analysis, research report, and presentation.

The [roadmap](docs/ROADMAP.md#current-status) records completed work and remaining studies.

## Data sources and licensing

Data come from [Galaxy10 DECaLS](https://zenodo.org/records/10845026), compiled by Leung and Bovy; images originate from DESI Legacy Imaging Surveys and class labels from Galaxy Zoo. The dataset is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0); see [the data record](docs/DATA.md). No software license has been selected for this repository.

The selected deduplicated file contains 17,675 images, distinct from the original release's 17,736; cleaning retains 17,655 for comparison.

The research plan is based on the team's revised proposal dated October 7, 2026. Original source documents are kept locally and are not uploaded. See [CONTRIBUTING.md](CONTRIBUTING.md) for collaboration and provenance records; the team must understand and independently verify preparation decisions and interpretations.
