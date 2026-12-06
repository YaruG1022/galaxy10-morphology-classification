"""Step 7.3 (non-training part): split overlap checks and a grid of augmented training images."""
import numpy as np
import torch

import plotstyle as ps
from common import CLASS_NAMES, FIG, PROC, RES, SEED, load_json, load_splits, save_json
from deep import gpu_transform

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402


def split_checks():
    sp = load_splits()
    rep = load_json(PROC / "dup_report.json")
    N = rep["N_loaded"]
    tr, va, te = (set(sp[k]) for k in ["train", "val", "test"])
    dropped = set(rep["dropped_indices"])
    out = {
        "train_val_overlap": len(tr & va), "train_test_overlap": len(tr & te), "val_test_overlap": len(va & te),
        "dropped_in_any_split": len(dropped & (tr | va | te)),
        "covers_all_kept": len(tr | va | te) + len(dropped) == N,
        "groups_straddling_splits": rep["groups_straddling_splits"],
        "sizes": {k: len(v) for k, v in sp.items()},
    }
    out["passed"] = (out["train_val_overlap"] == out["train_test_overlap"] == out["val_test_overlap"] ==
                     out["dropped_in_any_split"] == out["groups_straddling_splits"] == 0) and out["covers_all_kept"]
    save_json(out, RES / "sanity" / "split_checks.json")
    print("split checks:", out)
    assert out["passed"], out


def augment_grid():
    labels = np.load(PROC / "labels.npy")
    imgs = np.load(PROC / "images_u8.npy", mmap_mode="r")
    tr = np.asarray(load_splits()["train"])
    rng = np.random.default_rng(SEED)
    pick = np.concatenate([rng.choice(tr[labels[tr] == c], 2, replace=False) for c in range(8)])[:16]
    x = torch.from_numpy(np.stack([np.asarray(imgs[i]) for i in pick]))
    gen = torch.Generator().manual_seed(SEED)
    xa = gpu_transform(x, True, [0, 0, 0], [1, 1, 1], gen=gen).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    fig, axes = plt.subplots(4, 4, figsize=(6.4, 7.0))
    for ax, im, i in zip(axes.ravel(), xa, pick):
        ax.imshow(im)
        ax.set_title(CLASS_NAMES[labels[i]], fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.axhline(111.5, color="#ffffff", lw=0.4, alpha=0.5)
        ax.axvline(111.5, color="#ffffff", lw=0.4, alpha=0.5)
    fig.suptitle("Augmented training images (rotation ±180°, flips, resize 224); thin lines mark the centre",
                 fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout()
    ps.save(fig, FIG / "check_augment.png")
    # centring check: flux-weighted centroid of augmented images should stay near the centre
    g = xa.mean(-1)
    yy, xx = np.mgrid[:224, :224]
    w = np.clip(g - np.median(g, axis=(1, 2), keepdims=True), 0, None)
    cy = (w * yy).sum((1, 2)) / w.sum((1, 2))
    cx = (w * xx).sum((1, 2)) / w.sum((1, 2))
    off = np.hypot(cy - 111.5, cx - 111.5)
    res = {"centroid_offset_px_median": float(np.median(off)), "centroid_offset_px_max": float(off.max()),
           "labels_shown": [CLASS_NAMES[labels[i]] for i in pick]}
    save_json(res, RES / "sanity" / "augment_check.json")
    print("augment check:", res)


if __name__ == "__main__":
    (RES / "sanity").mkdir(parents=True, exist_ok=True)
    split_checks()
    augment_grid()
