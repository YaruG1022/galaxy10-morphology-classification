"""Step 4: EDA figures F1-F3."""
import numpy as np
import pandas as pd

import plotstyle as ps
from common import CLASS_NAMES, FIG, PROC, SEED, load_splits

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402


def f1_class_distribution(labels, split):
    counts = {s: np.bincount(labels[v], minlength=10) for s, v in split.items()}
    tot = sum(counts.values())
    order = np.argsort(tot)  # smallest at bottom of a horizontal chart -> largest on top
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    left = np.zeros(10)
    for k, s in enumerate(["train", "val", "test"]):
        vals = counts[s][order]
        ax.barh(np.arange(10), vals, left=left, height=0.7, color=ps.S[k],
                label=f"{s} (n={counts[s].sum():,})", edgecolor=ps.SURFACE, linewidth=1.0)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v > 260:  # label inside only when it fits
                ax.text(l + v / 2, i, f"{v}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if k == 0 else ps.INK)
        left = left + vals
    for i, t in enumerate(tot[order]):
        ax.text(t + 25, i, f"{t:,}", va="center", fontsize=8, color=ps.INK2)
    ax.set_yticks(np.arange(10))
    ax.set_yticklabels([CLASS_NAMES[c] for c in order])
    ax.set_xlabel("Images after duplicate check")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, tot.max() * 1.12)
    ratio = tot.max() / tot.min()
    ax.set_title(f"Class distribution (N={tot.sum():,}); largest/smallest = "
                 f"{tot.max():,}/{tot.min():,} = {ratio:.1f}x", loc="left")
    ax.legend(loc="lower right")
    ps.save(fig, FIG / "class_distribution.png")
    return ratio


def f2_sample_grid(labels, split, imgs):
    rng = np.random.default_rng(SEED)
    tr = np.array(split["train"])
    fig, axes = plt.subplots(10, 8, figsize=(8.0, 10.6))
    for c in range(10):
        pick = rng.choice(tr[labels[tr] == c], 8, replace=False)
        for j, i in enumerate(sorted(pick)):
            ax = axes[c, j]
            ax.imshow(imgs[i])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[c, 0].set_ylabel(CLASS_NAMES[c].replace(" without ", "\nwithout ").replace(" with ", "\nwith ")
                              .replace("In-between ", "In-between\n").replace("Unbarred ", "Unbarred\n")
                              .replace("Cigar-Shaped ", "Cigar-Shaped\n"),
                              rotation=0, ha="right", va="center", fontsize=8.5, color=ps.INK, labelpad=6)
    fig.suptitle("Random training images, 8 per class (256x256 RGB cutouts)", x=0.02, ha="left", y=0.995,
                 fontsize=10)
    fig.subplots_adjust(left=0.17, right=0.995, top=0.975, bottom=0.005, wspace=0.03, hspace=0.03)
    ps.save(fig, FIG / "sample_grid.png")


def f3_metadata(meta, keep):
    m = meta.iloc[keep]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.2), sharey=True)
    for ax, col, lab in [(axes[0], "redshift", "Redshift"), (axes[1], "pxscale", "Pixel scale (arcsec/pixel)")]:
        data = []
        for c in range(10):
            v = m.loc[m.label == c, col].values
            v = v[np.isfinite(v) & (v > 0)]
            data.append(v)
        bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker=".", markersize=2, markerfacecolor=ps.MUTED, markeredgecolor="none",
                                        alpha=0.5),
                        medianprops=dict(color=ps.INK, linewidth=1.2),
                        whiskerprops=dict(color=ps.INK2, linewidth=0.8), capprops=dict(color=ps.INK2, linewidth=0.8),
                        boxprops=dict(linewidth=0.8, edgecolor=ps.INK2))
        for b in bp["boxes"]:
            b.set_facecolor("#b7d3f6")
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(np.arange(1, 11))
        ax.set_yticklabels(CLASS_NAMES)
    axes[0].invert_yaxis()  # shared y: invert once so Disturbed is on top
    z = m["redshift"].values
    n_hidden = int((z > 0.35).sum())
    n_bad = int((~np.isfinite(z) | (z <= 0)).sum())
    axes[0].set_xlim(0, 0.35)
    axes[0].set_title("Redshift per class", loc="left")
    px = m["pxscale"].round(3).value_counts().sort_index()
    axes[1].set_title("Pixel scale per class", loc="left")
    axes[1].set_xlim(0.2, 0.6)
    fig.tight_layout()
    fig.text(0.01, -0.03, f"Redshift axis cut at 0.35: {n_hidden} outliers up to {np.nanmax(z):.2f} not shown; "
             f"{n_bad} NaN or <=0 values excluded.\nPixel scale takes only two values: " +
             ", ".join(f'{v:.3f}"/px ({n:,} images)' for v, n in px.items()) + ".",
             fontsize=8, color=ps.INK2, va="top")
    ps.save(fig, FIG / "metadata_by_class.png")


def main():
    FIG.mkdir(exist_ok=True)
    labels = np.load(PROC / "labels.npy")
    meta = pd.read_csv(PROC / "meta.csv")
    split = load_splits()
    imgs = np.load(PROC / "images_u8.npy", mmap_mode="r")
    keep = np.sort(np.concatenate([split[s] for s in ["train", "val", "test"]]))
    ratio = f1_class_distribution(labels, split)
    f2_sample_grid(labels, split, imgs)
    f3_metadata(meta, keep)
    m = meta.iloc[keep]
    summ = m.groupby("label")[["redshift", "pxscale"]].median()
    summ.index = CLASS_NAMES
    print("largest/smallest ratio:", round(ratio, 2))
    print(summ)
    summ.to_csv(PROC / "metadata_medians_by_class.csv")


if __name__ == "__main__":
    main()
