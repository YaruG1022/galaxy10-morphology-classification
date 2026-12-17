# Environment plan

To check the [archived results](../reproduction/README.md), install [the analysis packages](../requirements-reproduction.txt) in a clean Python 3.12 environment. Run `python reproduce_results.py` from the repository root. The training environment below is needed only to repeat the underlying experiments or run the full test suite.

**Status: local data preparation, EDA and handcrafted-feature dependencies verified on Python 3.12.4.** See `requirements-data.txt`, `requirements-eda.txt` and `requirements-features.txt`. The exploration and feature-audit notebooks have been executed locally. A project `.venv` supplies the pinned feature dependencies without changing the base installation; it was created with system-site-packages access to reuse already pinned base packages. The [reproduction protocol](FINAL_EVALUATION_PROTOCOL.md) records the local GPU environment and differences from Kamiak.

| Purpose | Proposed tools |
| --- | --- |
| Language and exploration | Python 3; Jupyter notebooks |
| Dataset access | h5py |
| Image processing and duplicate checks | scikit-image; ImageHash |
| Classical models and evaluation | scikit-learn; XGBoost |
| Deep learning | PyTorch; torchvision; timm |
| Interpretability | pytorch-grad-cam; attention rollout |
| Visualization | Matplotlib; seaborn; umap-learn |
| Research compute | Kamiak GPU resources and Slurm jobs |

The local data/EDA/feature requirements pin the versions actually used. Feature v1 uses scikit-image 0.25.2, scikit-learn 1.6.1 and umap-learn 0.5.9.post2; detailed runtime versions are recorded in `metadata/features_v1/summary.json`. The local comparison uses scikit-learn 1.6.1, XGBoost 3.2.0, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128 and timm 1.0.19. See `requirements-final.txt` for the unified installation. The two-environment run keeps training packages in a separate CUDA environment. Each deep run records its runtime in `config.json`. The classical run records its own versions in `runs/classical_v2/config.json`.

## Implementation layout

Training, evaluation and reporting scripts live at the repository root. Small split manifests and provenance data live in `metadata/`. Store the raw file and feature caches in `data/`. Training writes checkpoints and predictions under `runs/`. The 72 files in `reproduction/inputs/` are the archived copies. A replay writes to `runs/reproduced_v2/`, separate from training and final evaluation. The [README](../README.md#file-locations) lists the entry points and outputs.
