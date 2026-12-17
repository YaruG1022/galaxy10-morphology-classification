# Collaboration

Use the v2 indices and the [evaluation protocol](docs/FINAL_EVALUATION_PROTOCOL.md) for model training and evaluation. The [data record](docs/DATA.md) explains the neighbor groups. Only raw image descriptors can be shared across splits. Refit each preprocessing transform within each training fold.

## Changes

1. Create a focused branch from `main`, such as `docs/data-plan` or `feature/shared-split`.
2. Link the work to a task or experiment issue.
3. Describe the change and its verification in a pull request.
4. Request a teammate's review before merging when practical.
5. Keep raw data, secrets, model weights, and large run artifacts out of commits.

Review requests are a team convention. No enforced branch protection or required checks are configured at this stage.

## Research records

Record the dataset version and checksum, cleaning decisions, saved split identifier, random seeds, model checkpoint, preprocessing, tuning settings, compute resources, software versions, and code commit for each experiment.

Fit learned preprocessing on training data only. Keep test data out of tuning and model selection. Report failed or inconclusive experiments honestly. Do not mark targets as achieved until measured.

The [December 16–17 rerun](docs/reproduction/README.md) used the same v2 images as the December 7 Kamiak experiment. Keep the two sets of scores separate. Use the [saved predictions and training records](reproduction/README.md) to check the rerun tables and figures without repeating test inference. Keep new runs under `runs/` and preserve the archived inputs.

## Ownership

The initial responsibilities are listed in the README. Record actual contributions as work is completed, and update ownership when responsibilities change.

Repository access is managed by the owner. Collaborator usernames must be confirmed before invitations are sent.

## Licenses and assistance

Respect the source dataset's license and attribution. A repository software license has not yet been selected; the dataset license does not license the team's code.

Codex assisted with repository organization, data audit/preparation/validation scripts, visual screening of duplicate candidates, the exploratory scripts/figures/notebook, and the handcrafted-feature extraction, preprocessing, projection, diagnostics, validation and records. Metadata and EDA records identify this provenance. Independent team confirmation is not recorded.

The v1 feature audit covered training-only preprocessing and unsupervised projection. The later v2 comparison included classifier training, validation and test evaluation. Maintain an accurate record of assistance and independently verify the code, decisions and interpretations.
