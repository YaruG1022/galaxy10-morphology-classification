# Research roadmap

The schedule and checkpoints below come from the October 7, 2026 proposal. The [current status](#current-status) records what the team completed and which results are available here.

| Planned dates (2026) | Stage | Expected deliverable | Initial lead |
| --- | --- | --- | --- |
| Oct 8-14 | Repository, compute preparation, data integrity, duplicate checks, shared split | Verified data and saved split | Yaru Gao; Zijian Zhang for compute |
| Oct 15-21 | Exploratory analysis and hand-crafted features | Exploration notebook and feature table | Yaru Gao |
| Oct 22-28 | Classical tuning and first scratch-CNN runs | Baseline comparison | Zhongyan Zhang; Zijian Zhang |
| Oct 29-Nov 4 | First pretrained-model runs and shared evaluation | Initial ten-model comparison | Zijian Zhang; Zhongyan Zhang |
| Nov 5-18 | Remaining seeds, imbalance experiments, H1, interpretability | Comparison tables and error analysis | All members |
| Nov 19-29 | Final comparisons and rerun buffer | Frozen research results | All members |
| Nov 30-Dec 6 | Report, slides, and rehearsal | Draft research report and presentation | All members |
| Dec 7-14 | Present findings | Research presentation | All members |
| Dec 18 | Package final materials | Report, code, slides, and reproducibility records | All members |

## Readiness checkpoints

- **Initial review, Nov 4:** verified data and shared split; exploratory figures with interpretations; preliminary model comparisons; completed contributions and remaining tasks.
- **Results freeze, Nov 29:** complete seed runs, documented model comparisons, limitations, and error analysis.
- **Research package, Dec 18:** consistent report, code, presentation, data-access instructions, and experiment records.

## Current status

On November 3 the team completed the [v1 data checks](DATA.md), [exploratory analysis](eda/README.md) and [handcrafted features](features/README.md). The v2 split moved 87 images to keep neighboring cutouts together while preserving class counts in every partition. The model comparison used v2 throughout.

The report and slides present the December 7 Kamiak experiment. The original cluster checkpoints, per-image predictions and protocol amendments are unavailable here. The report and slides are separate deliverables.

On December 16–17 the local rerun followed the [evaluation protocol](FINAL_EVALUATION_PROTOCOL.md) with a 12-epoch limit. The [results and interpretation](reproduction/README.md) compare five classical models, five image networks and a majority baseline with the report. All 15 network checkpoints and seven classical settings reproduced their validation class predictions. The metadata comparison used validation only.

The [reproduction package](../reproduction/README.md) contains the predictions and training records needed to regenerate the rerun tables and plots. Raw images, caches and model weights stay local.

## Remaining work

- The 40-epoch validation study has training and plotting commands. The local rerun did not repeat it, so the package omits Figure 9.
- The pretrained-feature projection, model explanations, shared-error gallery, class-weight comparison and error analysis by redshift and pixel scale remain outside this package.
