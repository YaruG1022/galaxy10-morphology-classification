"""Step 8 figures F7-F10 and the preliminary H1 table (all on the validation split)."""
import numpy as np
import pandas as pd

import plotstyle as ps
from common import CLASS_NAMES, FIG, RES
from evaluate import DISPLAY

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FAM_ORDER = ["classical", "scratch CNN", "pretrained CNN", "pretrained transformer"]
DEEP = ["custom_cnn", "resnet50", "resnet50_noweight", "convnext_tiny", "vit_small", "swin_tiny"]


def f7_model_comparison(m):
    base = m[m.family == "baseline"].iloc[0] if (m.family == "baseline").any() else None
    d = m[m.family != "baseline"].copy()
    d["fam_i"] = d.family.map({f: i for i, f in enumerate(FAM_ORDER)})
    d = d.sort_values(["fam_i", "macro_f1"], ascending=[True, True]).reset_index(drop=True)
    # y positions with a gap between families (top = classical)
    ys, y, prev = [], 0.0, None
    for f in d.family[::-1]:
        if prev is not None and f != prev:
            y += 0.8
        ys.append(y)
        y += 1.0
        prev = f
    ys = np.array(ys[::-1])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(d) + 1.6))
    h = 0.36
    ax.barh(ys + h / 2, d.macro_f1, height=h, color=ps.S[0], label="Macro F1", edgecolor=ps.SURFACE, linewidth=1)
    ax.barh(ys - h / 2, d.accuracy, height=h, color=ps.S[1], label="Accuracy", edgecolor=ps.SURFACE, linewidth=1)
    for yy, v in zip(ys, d.macro_f1):
        ax.text(v + 0.006, yy + h / 2, f"{v:.3f}", va="center", fontsize=7, color=ps.INK2)
    for yy, v in zip(ys, d.accuracy):
        ax.text(v + 0.006, yy - h / 2, f"{v:.3f}", va="center", fontsize=7, color=ps.MUTED)
    ax.set_yticks(ys)
    ax.set_yticklabels(d.display)
    if base is not None:
        ax.axvline(base.macro_f1, color=ps.S[0], ls="--", lw=1)
        ax.axvline(base.accuracy, color=ps.S[1], ls="--", lw=1)
        ax.text(base.accuracy + 0.005, ys.max() + 0.75, f"majority baseline: acc {base.accuracy:.3f}, macro F1 "
                f"{base.macro_f1:.3f} (dashed)", fontsize=7, color=ps.INK2, va="bottom")
    # family labels at the right edge
    for f in FAM_ORDER:
        sel = ys[d.family.values == f]
        if len(sel):
            ax.text(1.005, sel.mean(), f, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8,
                    color=ps.INK2, style="italic")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(ys.min() - 0.8, ys.max() + 1.3)
    ax.set_xlabel("Validation score")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.94), ncol=2)
    ax.set_title("Model comparison on the validation split (one seed), grouped by family", loc="left")
    ps.save(fig, FIG / "model_comparison.png")


def representatives(m):
    reps = {}
    for fam, key in [("classical", "Best classical"), ("scratch CNN", "Custom CNN"),
                     ("pretrained CNN", "Best pretrained CNN"), ("pretrained transformer", "Best transformer")]:
        d = m[m.family == fam]
        if fam == "pretrained CNN":
            d = d[d.model != "resnet50_noweight"]  # ablation is not a representative
        if len(d):
            r = d.loc[d.macro_f1.idxmax()]
            reps[key] = r.model
    return reps


def f8_per_class_recall(m, pc):
    reps = representatives(m)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    n = len(reps)
    h = 0.8 / n
    yb = np.arange(10)
    for c in (0, 1):  # highlight Disturbed and Merging
        ax.axhspan(c - 0.48, c + 0.48, color="#f0efec", zorder=0)
    for k, (lab, model) in enumerate(reps.items()):
        r = pc[pc.model == model].set_index("class").loc[CLASS_NAMES, "recall"].values
        ax.barh(yb - 0.4 + h * (k + 0.5), r, height=h, color=ps.S[k], edgecolor=ps.SURFACE, linewidth=0.8,
                label=lab if DISPLAY[model] == lab else f"{lab}: {DISPLAY[model]}", zorder=2)
    ax.set_yticks(yb)
    ax.set_yticklabels(CLASS_NAMES)
    for t in ax.get_yticklabels()[:2]:
        t.set_fontweight("bold")
        t.set_color(ps.INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Recall (validation split)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=2, fontsize=7.5)
    ax.set_title("Per-class recall of four representative models (Disturbed and Merging shaded)", loc="left")
    ps.save(fig, FIG / "per_class_recall.png")
    return reps


def f9_confusion(m):
    from matplotlib.colors import LinearSegmentedColormap

    best = m[m.best].iloc[0]
    cm = pd.read_csv(RES / "confusion_val" / f"{best.model}.csv", index_col=0).values
    cmap = LinearSegmentedColormap.from_list("seqblue", [ps.SURFACE] + ps.SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            v = cm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if v > 0.55 else ps.INK)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Fraction of true class (row-normalised)")
    ax.set_title(f"Confusion matrix of the best model: {best.display} (val macro F1 {best.macro_f1:.3f})",
                 loc="left", fontsize=9.5)
    ps.save(fig, FIG / "confusion_best.png")


def f10_learning_curves():
    runs = [r for r in DEEP if (RES / "logs" / f"{r}.csv").exists()]
    ncol = 3
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9.0, 2.7 * nrow), squeeze=False)
    for ax, r in zip(axes.ravel(), runs):
        lg = pd.read_csv(RES / "logs" / f"{r}.csv")
        ax.plot(lg.epoch, lg.train_macro_f1, color=ps.S[0], lw=2, label="train (augmented, running)")
        ax.plot(lg.epoch, lg.val_macro_f1, color=ps.S[1], lw=2, label="validation")
        b = lg.val_macro_f1.idxmax()
        ax.plot(lg.epoch[b], lg.val_macro_f1[b], "o", ms=5, color=ps.S[1], mec=ps.SURFACE, mew=1.5)
        ax.annotate(f"best {lg.val_macro_f1[b]:.3f} @ ep {int(lg.epoch[b])}", (lg.epoch[b], lg.val_macro_f1[b]),
                    xytext=(0, -14), textcoords="offset points", ha="center", fontsize=7, color=ps.INK2)
        ax.set_title(DISPLAY[r], loc="left", fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro F1")
    for ax in axes.ravel()[len(runs):]:
        ax.axis("off")
    axes.ravel()[0].legend(loc="lower right", fontsize=7)
    fig.suptitle("Learning curves: training vs validation macro F1 per epoch", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    ps.save(fig, FIG / "learning_curves.png")


def h1_table(pc):
    models = [("resnet50", "CNN"), ("convnext_tiny", "CNN"), ("vit_small", "transformer"), ("swin_tiny", "transformer")]
    rows = []
    for mname, kind in models:
        d = pc[pc.model == mname].set_index("class")
        if len(d) == 0:
            continue
        rows.append({"model": DISPLAY[mname], "type": kind, "recall_Disturbed": d.loc["Disturbed", "recall"],
                     "recall_Merging": d.loc["Merging", "recall"]})
    t = pd.DataFrame(rows)
    for kind, lab in [("CNN", "CNN average"), ("transformer", "Transformer average")]:
        s = t[t.type == kind]
        if len(s):
            t = pd.concat([t, pd.DataFrame([{"model": lab, "type": kind,
                                             "recall_Disturbed": s.recall_Disturbed.mean(),
                                             "recall_Merging": s.recall_Merging.mean()}])], ignore_index=True)
    t.to_csv(RES / "h1_early_look_val.csv", index=False)
    print("H1 early look (preliminary: one seed, validation split)")
    print(t.round(3).to_string(index=False))
    return t


def main():
    m = pd.read_csv(RES / "metrics_val.csv")
    pc = pd.read_csv(RES / "per_class_val.csv")
    f7_model_comparison(m)
    reps = f8_per_class_recall(m, pc)
    print("representatives:", reps)
    f9_confusion(m)
    f10_learning_curves()
    h1_table(pc)


if __name__ == "__main__":
    main()
