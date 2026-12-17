# Dataset plan

**Status: local data preparation v1 completed on November 3, 2026; data v2 split repair completed on November 10, 2026.** The raw file is unchanged. A reviewed sample manifest and fixed partition indices are saved under `metadata/data_v1/`. Data v2 in `metadata/data_v2/` keeps neighboring galaxies that appear in each other's cutouts in one partition and is the split to use; see [Data preparation v2](#data-preparation-v2-neighbor-group-repair). See the [evaluation protocol](FINAL_EVALUATION_PROTOCOL.md) for model training.

## Source

- Dataset: Galaxy10 DECaLS, compiled by Henry Leung and Jo Bovy.
- Planned file: `Galaxy10_DECals_NoDuplicated.h5`.
- Download record: https://zenodo.org/records/10845026
- Dataset documentation: https://astronn.readthedocs.io/en/latest/galaxy10.html
- Dataset DOI cited in the proposal: https://doi.org/10.5281/zenodo.10845025
- Images: DESI Legacy Imaging Surveys; labels: Galaxy Zoo volunteer classifications.

The selected Zenodo record identifies the dataset license as Creative Commons Attribution 4.0 (CC BY 4.0), verified through `https://zenodo.org/api/records/10845026` on November 3, 2026. Cite the dataset creators and record. This dataset license does not establish a software license for the repository.

## Verified fields

The local file has 17,675 records. `images` has shape `(17675, 256, 256, 3)` and dtype `uint8`; `ans` has shape `(17675,)` and dtype `uint8`; the four metadata arrays have shape `(17675,)` and dtype `float64`. Labels are exactly 0 through 9.

| Field | Planned use |
| --- | --- |
| `images` | 256 x 256 color image input; g, r, and z band composites |
| `ans` | Class label, 0 through 9 |
| `ra`, `dec` | Sky coordinates for duplicate checks |
| `redshift` | Error analysis and a separate metadata ablation |
| `pxscale` | Zoom-level analysis and a separate metadata ablation |

The original release contains 17,736 images. Our verified NoDuplicated file contains 17,675; data preparation v1 retains 17,655. These are three different counts, not interchangeable versions of the same count.

## Class labels

| ID | Class |
| --- | --- |
| 0 | Disturbed |
| 1 | Merging |
| 2 | Round Smooth |
| 3 | In-between Round Smooth |
| 4 | Cigar-Shaped Smooth |
| 5 | Barred Spiral |
| 6 | Unbarred Tight Spiral |
| 7 | Unbarred Loose Spiral |
| 8 | Edge-on without Bulge |
| 9 | Edge-on with Bulge |

## Completed local preparation v1

Source: `Galaxy10_DECals_NoDuplicated.h5` from the Zenodo record above. Verified size: 2,726,423,918 bytes. MD5: `a920094d5e470e3705f4691c0d6dff54`. The source file has not been edited. The actual download timestamp was not recorded reliably; the preparation date is not a download date.

### Cleaning decisions

- Keep images whose redshift is missing, zero, or negative; do not fill or take absolute values. The raw array has 92 NaNs, two zeros and one negative value. Missing/nonpositive redshifts require separate decisions if metadata are later analyzed. Main comparisons use image inputs only.
- Exclude original row 11475: every image element has value 32, so no spatial morphology can be measured.
- No exact pixel duplicates were found by SHA-256 hashing all images.
- Sky screening within 5 arcseconds found 18 candidate edges forming 17 groups. All 18 pairs were visually inspected by Codex using full-image review sheets. Matching galaxy structures and background sources indicated redundant, shifted overlapping cutouts.
- For the 16 groups with consistent labels, keep the lowest original index and exclude 17 redundant rows (one group contains three views).
- Exclude both rows 1006 and 12442 in the overlapping-view group with conflicting labels 0 and 7. No label was selected or changed.
- Total exclusions: 1 constant image + 17 redundant views + 2 label-conflicting views = 20. Retained: 17,655.

These are Codex-assisted preparation decisions, not an independently confirmed team review. Evidence and per-group reasons are in `review_decisions.json`; the three visual review sheets are in ignored local `data/processed/preparation_v1/review_images/`.

### Near-duplicate screening method and limits

Images were converted to 32-by-32 grayscale thumbnails for 64-bit DCT perceptual hashing, with eight right-angle rotation/reflection variants. The initial union of sky neighbors, pHash Hamming distance <=4, and exact-pixel matches contained 21,504 pairs. Smooth galaxies can share coarse hashes.

For hash-only matches, secondary screening required aligned-thumbnail correlation >=0.995, RMSE <=8 pixel levels, and dHash distance <=8. Sky-neighbor or exact-pixel flags were always kept for review. All initial matches and secondary assessments are retained in CSV files; 18 pairs remained, all from sky proximity. No image was removed solely because its hash matched.

The thresholds are documented engineering choices, not calibrated duplicate probabilities. This procedure cannot prove the absence of duplicates outside these thresholds, arbitrary crops, or different fields of view. Any newly identified duplicate affecting the split requires a new version and a rerun of affected experiments.

Sky positions are mapped to three-dimensional unit vectors, then searched by chord distance; this handles RA wrap-around and declination correctly. See the [SciPy query_pairs documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_pairs.html). Group separation follows the principle that related observations must not cross partitions; see [scikit-learn's grouped and stratified splitting guidance](https://scikit-learn.org/stable/modules/cross_validation.html).

### Frozen shared split

Seed: **42**. Original row indices are **zero-based positions in the unchanged raw HDF5**, never positions in a renumbered filtered array. Integer per-class quotas are allocated by largest remainders, then shuffled deterministically. Related retained candidates would be kept together; all reviewed redundant groups in v1 now have at most one retained view.

| Class | Raw | Retained | Train | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| 0 | 1081 | 1080 | 756 | 162 | 162 |
| 1 | 1853 | 1844 | 1291 | 277 | 276 |
| 2 | 2640 | 2640 | 1848 | 396 | 396 |
| 3 | 2021 | 2021 | 1415 | 303 | 303 |
| 4 | 333 | 333 | 233 | 50 | 50 |
| 5 | 2040 | 2039 | 1427 | 306 | 306 |
| 6 | 1823 | 1821 | 1275 | 273 | 273 |
| 7 | 2600 | 2597 | 1818 | 390 | 389 |
| 8 | 1419 | 1417 | 992 | 213 | 212 |
| 9 | 1865 | 1863 | 1304 | 280 | 279 |
| **Total** | **17,675** | **17,655** | **12,359** | **2,650** | **2,646** |

The resulting proportions are approximately 70.003%, 15.010%, and 14.987%; small differences are due to integer per-class allocation. Each of the ten classes appears in every partition.

For modeling, use the data v2 index files described below; they supersede these v1 files, which stay unchanged for provenance. Do not create another random split. Fit feature scaling, PCA, imputation, and scratch-model normalization on training data only (inside training folds for cross-validation). No learned preprocessing statistics have been fitted during preparation. Keep the test set closed until choices are frozen.

Independent validation checked source/manifest hashes, labels against raw data, exclusions, complete/disjoint membership, per-class counts, and absence of known candidate edges crossing partitions. Run `python validate_data_preparation.py` to repeat it. This checks recorded invariants, not astronomical label correctness.

### Files and storage

- `metadata/data_v1/sample_manifest.csv`: every raw row, inclusion flag, reason, label, group, metadata flags, split.
- `metadata/data_v1/review_decisions.json`: visual review provenance, groups and exclusions.
- `metadata/data_v1/duplicate_candidates.csv`: 18 final review pairs.
- `metadata/data_v1/initial_screen_matches.csv` and `image_screen_assessment.csv`: complete screening trail.
- `metadata/data_v1/scan.json`: source identity, method thresholds, versions and cache checksum.
- `metadata/data_v1/summary.json`: frozen seed, counts, hashes, limitations.
- `metadata/data_v1/{train,validation,test}_indices.json`: original-row indices of the v1 split; superseded by data v2 for modeling.
- `data/processed/preparation_v1/`: ignored caches and visual review sheets.

Raw images and local caches stay under ignored `data/`. Small text metadata are under `metadata/` for deliberate version control. This preparation was performed locally; Kamiak environment setup and data transfer have not been verified. No repository upload is implied.

## Data preparation v2: neighbor-group repair

Completed on November 10, 2026 by Zijian Zhang with Claude Code assistance; independent team review is not yet recorded. Records are in `metadata/data_v2/`. Run `python validate_data_v2.py --output runs/data_v2/validation_report.json` to repeat the checks without replacing the original record.

### Why v1 needed a repair

Data v1 screened sky pairs only within 5 arcseconds. Each image is a 256 x 256 cutout, 67.1 arcseconds wide at 0.262 arcsec/pixel (16,866 raw images) or 134.1 arcseconds wide at 0.524 arcsec/pixel (809 raw images). Galaxies a few to a few tens of arcseconds apart, mostly members of the same merging system, therefore appear in each other's cutouts, and the two images show largely the same field, shifted. Data v1 allowed such images to fall into different partitions, which lets a model see a shifted view of some validation or test images during training.

### Linking rule

Two retained images are linked when either image's centre lies inside the other image's cutout: both tangent-plane offsets (RA x cos Dec and Dec) are below the larger of the two half-widths, 128 pixels times the pixel scale (33.5 or 67.1 arcseconds). Linked images form groups as connected components. Data v1 candidate pairs are linked too, but none of them has two retained members.

The rule finds 114 pairs among the retained images, 5.0 to 60.3 arcseconds apart (median 12.1). They form 112 groups of two or three images (225 images in total), and 89 of the pairs are Merging-Merging. Data v1 placed 47 of these groups in more than one partition.

Grouping removes no image; it only constrains partition membership. A link does not mean that the two images show the same galaxy, and a source visible only near a cutout edge is not linked.

### Allocation

Data v2 starts from the v1 assignment and keeps the 20 v1 exclusions. Each group that spans partitions moves to the partition holding most of its members; ties prefer train, then validation, then test, the v1 tie order. Every v1 per-class count is then restored by moving randomly chosen ungrouped images of the same class in the opposite direction (`numpy.random.default_rng(42)`).

| Change from v1 | Images |
| --- | ---: |
| Group consolidated: validation to train | 23 |
| Group consolidated: test to train | 17 |
| Group consolidated: test to validation | 7 |
| Quota restored: train to validation | 16 |
| Quota restored: train to test | 24 |
| **Total** | **87** |

Per-class counts in every partition are identical to v1 (see the table above). Of the 87 changed images, 63 are Merging. Validation and test each exchange about 1% of their images (23 and 24), and training exchanges 40 of 12,359.

### Validation

`validate_data_v2.py` recomputes the links with a declination sweep instead of a KD-tree. It then checks the recorded hashes and the raw MD5; exclusions, labels and redshift flags unchanged from v1; complete, disjoint membership; per-class counts equal to v1; no linked pair or group across partitions; every change from v1 recorded and explained; and that the assignment is reproduced from v1 and the seed. The original record is `metadata/data_v2/validation_report.json`. The rerun explicitly checks boolean predicates separately from zero violation counts.

### How the v2 models use the v1 features

The [feature report](features/README.md) is a generated record of the v1 split. Its checksum is part of the v1 feature manifest. Keep notes about later splits here so that rebuilding the report preserves them.

The v2 split replaces 40 of the 12,359 training images. The classical models reuse only the raw per-image descriptors, indexed by the original HDF5 row. They refit imputation, scaling and PCA within each v2 training fold and then on the v2 training set for the final fit. The scratch network uses channel statistics from v2 training images. The v1 partition exports and exploratory plots still describe the original split.

### Files

- `sample_manifest.csv`: same columns as v1; `group_id` is the smallest original row in the neighbor group and `split` is the v2 partition.
- `train_indices.json`, `validation_indices.json`, `test_indices.json`: original-row indices for loading.
- `neighbor_pairs.csv`: the 114 linked pairs with separations, offsets and v1/v2 partitions.
- `changes_from_v1.csv`: the 87 changed rows with reasons.
- `summary.json`: counts, rule, seed, hashes and software versions. `validation_report.json`: the checks above.
