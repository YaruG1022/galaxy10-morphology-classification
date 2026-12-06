"""Doc-ready versions of Figures 1-3 for Midpoint_Checkin_Post.docx.

Same data as F4 (gini_m20), F8 (per_class_recall) and F9 (confusion_best): training split for Figure 1,
validation split for Figures 2-3 (the test split is never read). Sized for the document's text width
(US Letter, 1-inch margins = 6.5 in), Helvetica-metric font to sit next to the Arial body text, white
background, and no in-figure titles because the document captions carry them. Writes figures/doc/*.png.
"""
import json

import numpy as np
import pandas as pd

import plotstyle as ps
from common import CLASS_NAMES, FEAT, FIG, PROC, RES, load_splits
from evaluate import DISPLAY
from figures import representatives

import matplotlib.pyplot as plt  # noqa: E402  (backend set by plotstyle)
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

OUT = FIG / "doc"
WIDTH = 6.5  # in, text width of the document
DPI = 300
WHITE = "#ffffff"
BAND = "#efeeea"  # neutral fill: H1 rows (Figure 2), diagonal cells (Figure 3)
MINUS = "−"


def style():
    ps.apply()
    plt.rcParams.update({
        "font.family": "Nimbus Sans",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
        "savefig.bbox": "standard",  # keep the exact canvas size so 100% in Word = 6.5 in
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.linewidth": 0.5,
    })


def neg(v, fmt=".2f"):
    return format(v, fmt).replace("-", MINUS)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.savefig(p, dpi=DPI)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"saved {p} ({w:.2f} x {h:.2f} in)")


def fig1_gini_m20():
    with open(FEAT / "feature_names.json") as f:
        names = json.load(f)["astro"]
    astro = np.load(FEAT / "handcrafted.npz")["astro"]
    labels = np.load(PROC / "labels.npy")
    tr = np.asarray(load_splits()["train"])
    g, m20, y = astro[tr, names.index("gini_G")], astro[tr, names.index("M20")], labels[tr]
    ok = np.isfinite(g) & np.isfinite(m20)
    xlo, xhi = np.percentile(m20[ok], [0.5, 99.5])
    ylo, yhi = np.percentile(g[ok], [0.5, 99.5])
    med = pd.read_csv(FEAT / "feature_medians_train.csv", index_col=0).loc[CLASS_NAMES]  # numbers in the caption

    wrap = {"In-between Round Smooth": "In-between\nRound Smooth"}  # the one name wider than a panel
    fig, axes = plt.subplots(2, 5, figsize=(WIDTH, 3.6), sharex=True, sharey=True, layout="constrained")
    for c, ax in enumerate(axes.ravel()):
        sel = ok & (y == c)
        ax.scatter(m20[ok & ~sel], g[ok & ~sel], s=0.3, c=ps.GRAY_POINTS, linewidths=0, rasterized=True)
        ax.scatter(m20[sel], g[sel], s=0.8, c=ps.S[0], linewidths=0, alpha=0.6, rasterized=True)
        mx, my = med.iloc[c]["M20"], med.iloc[c]["gini_G"]
        ax.plot(mx, my, "o", ms=5.5, mfc=WHITE, mec=ps.INK, mew=1.1, zorder=5)
        ax.annotate(neg(mx), (mx, my), xytext=(-5, 5), textcoords="offset points", ha="right", va="bottom",
                    fontsize=6.5, color=ps.INK, zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground=WHITE)])
        ax.set_title(wrap.get(CLASS_NAMES[c], CLASS_NAMES[c]), loc="left", fontsize=7.5, pad=12.5, color=ps.INK,
                     linespacing=1.1)
        ax.text(0, 1.035, f"n={int((y == c).sum()):,}", transform=ax.transAxes, fontsize=6.4, color=ps.INK2,
                ha="left", va="bottom")
        ax.set_xlim(xhi, xlo)  # M20 reversed (Lotz et al. 2004 convention)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks([-1.0, -1.5])
        ax.set_yticks([0.25, 0.30, 0.35, 0.40])
        ax.tick_params(labelsize=7)
    fig.supxlabel("M20 (axis reversed)", fontsize=8, color=ps.INK2)
    fig.supylabel("Gini", fontsize=8, color=ps.INK2)
    handles = [Line2D([], [], ls="none", marker="o", ms=4, mfc=ps.S[0], mec="none", label="galaxies of this class"),
               Line2D([], [], ls="none", marker="o", ms=4, mfc=ps.GRAY_POINTS, mec="none",
                      label="all other training galaxies"),
               Line2D([], [], ls="none", marker="o", ms=5.5, mfc=WHITE, mec=ps.INK, mew=1.1,
                      label="class median, labelled with its M20")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=7.5, handletextpad=0.3,
               columnspacing=1.6, borderaxespad=0.2)
    save(fig, "fig1_gini_m20.png")
    print(med[["M20", "gini_G"]].round(3))


def fig2_per_class_recall():
    m = pd.read_csv(RES / "metrics_val.csv")
    pc = pd.read_csv(RES / "per_class_val.csv")
    models = list(representatives(m).values())
    assert models == ["xgboost", "custom_cnn", "convnext_tiny", "swin_tiny"], models  # the four the caption names
    role = {"xgboost": "best classical", "custom_cnn": "CNN from scratch", "convnext_tiny": "best pretrained CNN",
            "swin_tiny": "best transformer"}
    marker, ms = ["o", "s", "D", "^"], [6.0, 5.4, 5.2, 6.4]
    off = np.array([-0.3, -0.1, 0.1, 0.3])  # dodge inside each class row, top to bottom = legend order
    support = pc[pc.model == models[0]].set_index("class").loc[CLASS_NAMES, "support"].astype(int).values

    fig, ax = plt.subplots(figsize=(WIDTH, 4.2), layout="constrained")
    ax.axhspan(-0.5, 1.5, color=BAND, lw=0, zorder=0)
    for b in np.arange(1.5, 9.5, 1.0):
        ax.axhline(b, color=ps.GRID, lw=0.6, zorder=1)
    for k, mod in enumerate(models):
        r = pc[pc.model == mod].set_index("class").loc[CLASS_NAMES, "recall"].values
        ax.plot(r, np.arange(10) + off[k], ls="none", marker=marker[k], ms=ms[k], mfc=ps.S[k], mec=WHITE, mew=0.8,
                zorder=3, label=f"{DISPLAY[mod]} ({role[mod]})")
    ax.text(0.993, 0.5, "H1 classes", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
            style="italic", color=ps.INK2)
    ax.set_yticks(np.arange(10))
    ax.set_yticklabels([f"{c} (n={n})" for c, n in zip(CLASS_NAMES, support)])
    for t in ax.get_yticklabels()[:2]:
        t.set_fontweight("bold")
        t.set_color(ps.INK)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(9.5, -0.5)  # Disturbed on top
    ax.set_xlim(0.3, 1.0)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", which="major", color=ps.GRID, lw=0.6)
    ax.set_xlabel("Recall on the validation split (n = validation images per class)")
    ax.spines["left"].set_visible(False)
    fig.legend(loc="outside upper center", ncol=2, fontsize=7.5, handletextpad=0.3, columnspacing=2.0,
               borderaxespad=0.2)
    save(fig, "fig2_per_class_recall.png")


def fig3_confusion():
    m = pd.read_csv(RES / "metrics_val.csv")
    best = m[m.best].iloc[0]
    assert best.model == "convnext_tiny", best.model  # the caption describes ConvNeXt-Tiny
    cm = pd.read_csv(RES / "confusion_val" / f"{best.model}.csv", index_col=0).loc[CLASS_NAMES, CLASS_NAMES]
    P = 100 * cm.values  # row-normalised, percent
    pc = pd.read_csv(RES / "per_class_val.csv")
    support = pc[pc.model == best.model].set_index("class").loc[CLASS_NAMES, "support"].astype(int).values
    offd = P.copy()
    np.fill_diagonal(offd, np.nan)
    a = np.nan_to_num(offd)
    top3 = [tuple(t) for t in np.dstack(np.unravel_index(np.argsort(-a.ravel())[:3], a.shape))[0]]
    vmax = 10.0
    assert np.nanmax(offd) <= vmax

    # diagonal cells (NaN) get a neutral fill: they show recall and are not on the error scale
    cmap = LinearSegmentedColormap.from_list("seqblue", [WHITE] + ps.SEQ_BLUE).with_extremes(bad=BAND)
    fig, ax = plt.subplots(figsize=(WIDTH, 5.25), layout="constrained")
    im = ax.imshow(offd, cmap=cmap, vmin=0, vmax=vmax)
    for i in range(10):
        for j in range(10):
            v = P[i, j]
            if i == j:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, fontweight="bold", color=ps.INK)
            elif v > 0:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                        color=WHITE if v >= 0.65 * vmax else (ps.INK if v >= 1 else ps.MUTED))
    for i, j in top3:
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ps.INK, lw=1.4, zorder=4))
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticklabels([f"{c} (n={n})" for c, n in zip(CLASS_NAMES, support)])
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="major", visible=False)
    ax.grid(which="minor", color=WHITE, lw=1.6)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class (n = validation images)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, aspect=30)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label("Off-diagonal cells: % of the true class", fontsize=7.5, color=ps.INK2)
    handles = [Rectangle((0, 0), 1, 1, fc=BAND, ec="none", label="diagonal: recall (%)"),
               Rectangle((0, 0), 1, 1, fill=False, ec=ps.INK, lw=1.4, label="three largest confusions")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=7.5, handlelength=1.2,
               handleheight=1.2, columnspacing=2.0, borderaxespad=0.2)
    save(fig, "fig3_confusion_convnext_tiny.png")
    print("top-3 off-diagonal:", [(CLASS_NAMES[i], CLASS_NAMES[j], round(P[i, j], 1)) for i, j in top3])


if __name__ == "__main__":
    style()
    fig1_gini_m20()
    fig2_per_class_recall()
    fig3_confusion()
