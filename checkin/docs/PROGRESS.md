# PROGRESS — Galaxy10 DECaLS midpoint check-in

Plan: `CHECKIN_PLAN.md`. `$PROJ` = `/weka/data/lab/yan/zijian/575`.
User constraints: env + data inside `$PROJ`; never use node **sn19** (all jobs `--exclude=sn19`).

## Environment (step 1.1, recorded 2026-11-10)
- Login host: `login-p3n02.kamiak.wsu.edu` (Kamiak).
- SLURM account `yan`, QoS `normal`. Default partition `kamiak` = backfill, `PreemptMode=REQUEUE`, MaxTime 7 days.
- GPU nodes reachable through `kamiak` (from `sinfo -N -o "%N %G %P %f"`):
  - sn14: 2x A100-40GB (cascadelake), sn15: 4x A100-PCIE-40GB (icelake)
  - sn16 (maint), sn17, sn18: 4x H100-80GB (sapphirerapids)
  - sn19: 2x H100-94GB — **excluded per user**
- GPU driver on sn15: 535.274.02 (CUDA 12.2) → PyTorch cu121 wheels.
- Disk: `/home` 15 GB free of 94 GB (small → not used); `/weka/data` 1.1 TB free (project lives here); `/weka/scratch` 14 TB free.
- Conda env: `$PROJ/env` (Python 3.11.18, conda-forge), caches in `$PROJ/cache/{hf,torch,pip,conda_pkgs}`.

## Checklist
- [x] 1. Environment inspected, `$PROJ` layout created, env `$PROJ/env` built
- [x] 2. Data downloaded + checksum verified (md5 a920094d5e470e3705f4691c0d6dff54 OK); pretrained weights cached
- [x] 3. Convert / duplicate check / split (job 31677400, re-split 31677412 after hash-rule fix)
- [x] 4. EDA figures F1–F3 (layout fixes applied and re-rendered)
- [x] 5. Hand-crafted features + F4–F5 (job 31677402: 8.3 s on 32 cores, 1 segmentation fallback)
- [x] 6. Classical models + F6 (job 31677416, 6.5 min on 32 cores)
- [x] 7.3 Sanity checks (split + augment PASS; overfit ResNet-50 PASS; custom CNN FAIL at 60 and 240 steps, PASS (100%) at 1,200 steps -> not a bug)
- [x] 7. Deep models (6 runs, all COMPLETED, 0 preemptions; 0.40 GPU-h incl. sanity jobs)
- [x] 8. Evaluation + F7–F11 + H1 table (job 31677540 + figure re-render job)
- [x] 9. `midpoint_summary.md` + `checkin_bundle.zip`

## Log
- 2026-11-10 16:35 Zenodo record 10845026 lists `Galaxy10_DECals_NoDuplicated.h5`, 2,726,423,918 bytes, md5 `a920094d5e470e3705f4691c0d6dff54`. Download started (wget -c, ~0.8 MB/s, then switched to 12 parallel range requests).
- 2026-11-10 16:44 All four timm tags exist as specified (`resnet50.a1_in1k`, `convnext_tiny.fb_in1k`, `vit_small_patch16_224.augreg_in1k`, `swin_tiny_patch4_window7_224.ms_in1k`); weights cached in `cache/hf`.
  Note: `vit_small_patch16_224.augreg_in1k` was pretrained with mean/std = 0.5/0.5 (not ImageNet mean/std) → deep.py uses each model's own `pretrained_cfg` normalization (deviation, see summary).
- 2026-11-10 16:52 Download complete, md5 matches the Zenodo API value.
- 2026-11-10 16:54 Step 3 (job 31677400, cn184): N = 17,675; keys ans/dec/images/pxscale/ra/redshift as expected.
  Metadata: redshift 92 NaN, 1 negative (-1.2e-4), 2 zero, 7 > 0.5 (max 1.44); pxscale has 2 values (0.262: 16,866; 0.524: 809); ra/dec clean (dec < 0 is just the southern sky).
  Sky pairs: <1" 0, <3" 6, <10" 67, <30" 120. Hash pairs (Hamming <= 2): 382 (31 at 0, 0 at 1, 351 at 2).
- **PROBLEM (stop-and-report):** the literal plan rule (hash <= 2 => same object) would drop 416 images incl. 124 label-conflict groups.
  Checked: 0 of 382 hash pairs are within 30" on the sky (median separation ~50 deg); pixel correlation max 0.79 / median 0.54, no identical images; label agreement 25%.
  Visual check (results/dedup_check/hash_pairs.png): clearly different galaxies -> pHash collisions of centred, similar-looking galaxies.
  The 6 sky pairs at 2-3" ARE the same galaxy (offset cutouts, results/dedup_check/sky_pairs.png; 1 with conflicting labels), and 3-30" pairs are mostly the same merging system centred on different components (sky_pairs_3_30.png). Per plan these are kept and grouped.
  **Deviation applied:** a hash match counts as the same object only if the pair is also < 30" apart on the sky (`dedup_split.py --hash-rule require-sky`). Result: 0 dropped. Literal-rule numbers are kept in dup_report.json (`literal_plan_rule`). Reported to user.
- 2026-11-10 16:59 Re-split (job 31677412): 116 multi-member groups (234 images, max size 3), none straddle splits. Split 12,372 / 2,653 / 2,650 (70.0/15.0/15.0%). Largest/smallest class = 2,640/333 = 7.9x.
  Features: 1 segmentation fallback, 1 image needed the noise floor (corner MAD and std both 0); asymmetry_A and gini_G NaN for 1 image (median-imputed in the classical pipeline).
- 2026-11-10 17:05 Sanity job 31677423 (sn15, A100-PCIE-40GB, 4 CPUs because the free A100 node had only 4 free cores; GPU nodes sn17/sn18 free slots are held for higher-priority camas jobs):
  - Split checks PASS (no overlap, no dropped index in any split, no group straddling splits).
  - Augment grid `figures/check_augment.png`: galaxies stay centred (flux-centroid offset median 4.6 px), labels match the class names.
  - Overfit ResNet-50 (256 imgs, 30 ep, no aug): train acc (eval mode) 0.965 -> PASS.
  - Overfit custom CNN (256 imgs, 30 ep, batch 128 = 2 steps/epoch = 60 steps): 0.586 -> FAIL. Loss falls steadily 2.39 -> 0.85, ResNet-50 shares the same data/label/loop code and passes -> likely step budget, not a bug.
    Diagnostic job 31677428: same test with batch 32 (240 steps). custom_cnn full run (31677429) depends on it passing (afterok).
- 2026-11-10 17:08 Submitted deep runs (kamiak partition, --exclude=sn19, --requeue, 1 GPU, 4 CPUs, 32 GB, 4 h): resnet50 31677426, vit_small 31677427, custom_cnn 31677429, convnext_tiny 31677430, swin_tiny 31677431, resnet50_noweight 31677432.
- 2026-11-10 17:08 Classical (job 31677416, cn177, 32 cores; 5-fold CV on train, macro F1):
  logreg C=1 (CV 0.588, val 0.595); kNN k=15 (CV 0.394, val 0.403); SVM C=10 gamma=scale (CV 0.563, val 0.559);
  RF depth=None leaf=3 (CV 0.625, val 0.638); XGBoost depth=6, 209 trees (CV 0.652, val 0.662). F6 from XGBoost: top = axis ratio q, HOG-PC1, M20, asymmetry A.
  Note: sklearn 1.9 warns that SVC(probability=True) is deprecated (removal in 1.11); still works here.
- Saved `results/env_freeze.txt` (70 packages) and `results/configs.json`.
- 2026-11-10 17:12 resnet50 (31677426, sn15 A100): best val macro F1 0.833 @ ep 15, 147 s. vit_small (31677427, sn14 A100): 0.858 @ ep 13, 127 s.
- 2026-11-10 17:13 Blank scan (31677433): only image #11475 is blank (all pixels = 32; label Unbarred Tight Spiral; train split). 0.1th percentile of per-image pixel std is 13.7. Kept for this run (1/12,372 of train); flagged in summary.
- 2026-11-10 17:14 CNN diagnostic batch 32 / 30 ep (240 steps): 0.715 -> FAIL again, loss still falling (2.39 -> 0.87). custom_cnn run 31677429 cancelled (its afterok dependency can no longer be met).
  Longer diagnostic 31677437 (batch 32, 150 ep = 1,200 steps) submitted; custom_cnn re-submitted as 31677438 (afterok:31677437).
- 2026-11-10 17:14 convnext_tiny (31677430, sn15): best val macro F1 0.871 @ ep 13, 226 s. swin_tiny (31677431, sn14): 0.862 @ ep 13, 259 s.
- 2026-11-10 17:15 Queue: only sn15 (A100) can take 4-CPU jobs, est. start 17:58; the scheduler planned with the 4 h limit, so the custom CNN would have waited until ~22:00.
  Fixes: cancelled 31677437/31677438; one job 31677475 = CNN overfit diagnostic (batch 32, 150 ep, --strict) followed by the full custom_cnn run (1:30 limit);
  resnet50_noweight 31677432 put on hold (could-priority) and its limit cut to 40 min, release once the custom CNN is running.
- 2026-11-10 17:16 Preliminary evaluation (31677482) with 9 models works: best = ConvNeXt-Tiny (val macro F1 0.871, acc 0.882, AUC 0.986). F11 test (31677462) OK.
- 2026-11-10 17:28 Job 31677475 (sn15): CNN overfit diagnostic batch 32 x 150 ep (1,200 steps): train acc (eval mode) 1.000 -> PASS (already 100% at ep 100; 0.926 running acc at ep 50).
  Conclusion: the scratch CNN memorises 256 images given enough optimizer steps; the plan's 30-epoch test gives it only 60 steps at batch 128. Not a code bug. Full custom_cnn run started in the same job. resnet50_noweight released.
- 2026-11-10 17:34 custom_cnn (31677475, sn15): best val macro F1 0.818 @ ep 39/40, 275 s. resnet50_noweight (31677432, sn15): 0.842 @ ep 14, 146 s.
- 2026-11-10 17:37 Final evaluation (31677540): 12 rows in results/metrics_val.csv; best = ConvNeXt-Tiny (acc 0.882, macro F1 0.871, bal. acc 0.880, AUC 0.986). F7-F11 + H1 table written. Figure layout fixes (F3 titles, F7 legend, F8 legend label) re-rendered in a short CPU job.
- 2026-11-10 17:45 midpoint_summary.md written (all numbers from results/*.csv, results/runs/*.json, dup_report.json); bundle created.
- 2026-11-10 19:50 Midpoint_Checkin_Post.docx (team's post, uploaded by the user): filled its three figure placeholders.
  `src/doc_figures.py` -> `figures/doc/fig1_gini_m20.png`, `fig2_per_class_recall.png`, `fig3_confusion_convnext_tiny.png` (300 dpi, 6.5 in = Letter text width, Helvetica-metric font, no in-figure titles; originals in `figures/` unchanged).
  Fig 1 adds class-median markers labelled with median M20; Fig 2 is a dodged dot plot (x from 0.3) with n per class; Fig 3 colours only off-diagonal cells (0-10 %), shows recall on a gray diagonal and boxes the three largest confusions.
  Rendered on the login node (light plotting from CSV/npz, no training data images). Docx passes the OOXML schema check; text unchanged except one caption number.
  Correction: Edge-on with Bulge median M20 is -1.6748 -> "-1.49 to -1.67", not "-1.68" (rounding error in midpoint_summary.md, copied into the doc caption); fixed in both. Bundle rebuilt.
- 2026-11-10 21:27 Team repo (github.com/YaruG1022/galaxy10-morphology-classification, public) cloned to `galaxy10-morphology-classification/`, branch `feature/data-v2-neighbor-groups`. NOT committed or pushed (awaiting the user).
  Finding: the repo's frozen data v1 split (17,655 retained after 20 exclusions; 12,359 / 2,650 / 2,646) differs from this run's split (17,675; 12,372 / 2,653 / 2,650); ~70 % of v1 val/test is in our train. All our doc-listed data issues (6 same-galaxy pairs, conflicting pair 1006/12442, blank #11475) are already excluded in v1.
  Deviation found in v1: it screened sky pairs only within 5". Rule "either centre inside the other's 256-px cutout" (half-width 128 px x pxscale = 33.5" or 67.1") gives 114 retained pairs (5.0-60.3", 89 Merging-Merging), 112 groups; v1 puts 47 groups in more than one partition.
  Data v2 = minimal repair of v1 (`prepare_split_v2.py`): groups consolidated to their majority partition (ties train > validation > test), per-class quotas restored with random ungrouped same-class images (rng 42). 87 assignments changed (47 consolidated + 40 quota); per-class counts and exclusions identical to v1; 23 val / 24 test / 40 train images exchanged; 63 of 87 are Merging. Records in `metadata/data_v2/` (CRLF like v1).
  `validate_data_v2.py` (independent Dec-sweep link search, hashes, raw md5, membership, counts, change records, reproduction from v1 + seed): all checks passed. Docs updated: README (EN + ZH), DATA.md (v2 section), EXPERIMENT_PLAN, ROADMAP, features README, CONTRIBUTING (assistance note). Repo EDA/feature code still reads data_v1 (teammate modules, not changed).
  Ran on the login node (HDF5 metadata arrays + one md5 pass, ~7 s per script). Check-in models not yet rerun on v2.
