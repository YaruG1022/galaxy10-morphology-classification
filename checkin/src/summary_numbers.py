"""Print every number the midpoint summary needs, straight from the result files (validation split only)."""
import json

import numpy as np
import pandas as pd

from common import CLASS_NAMES, RES
from evaluate import DISPLAY
from figures import representatives

m = pd.read_csv(RES / "metrics_val.csv")
pc = pd.read_csv(RES / "per_class_val.csv")


def fmt_time(s):
    if pd.isna(s):
        return "–"
    return f"{s:.0f} s" if s < 600 else f"{s / 60:.1f} min"


print("## Results table (markdown)")
print("| Model | Family | Accuracy | Macro F1 | Balanced acc. | ROC-AUC (OvR macro) | Parameters / size | Training time | Hardware |")
print("|---|---|---|---|---|---|---|---|---|")
for _, r in m.iterrows():
    name = f"**{r.display}** (best)" if r.best else r.display
    size = "–" if r.params == 0 or pd.isna(r.params) else (f"{r.params / 1e6:.2f} M" if r.family not in ("classical", "baseline") else f"{int(r.params):,} {r.size_note}")
    hw = "1× " + r.hardware.replace("NVIDIA ", "") if isinstance(r.hardware, str) and "NVIDIA" in r.hardware else r.hardware
    print(f"| {name} | {r.family} | {r.accuracy:.3f} | {r.macro_f1:.3f} | {r.balanced_accuracy:.3f} | {r.roc_auc_ovr_macro:.3f} | {size} | {fmt_time(r.train_time_s)} | {hw} |")

reps = representatives(m)
print("\n## Per-class recall, representatives:", reps)
cols = list(reps.items())
print("| Class | " + " | ".join(f"{k}: {DISPLAY[v]}" for k, v in cols) + " |")
print("|---|" + "---|" * len(cols))
for c in CLASS_NAMES:
    vals = [pc[(pc.model == v) & (pc["class"] == c)].recall.values[0] for _, v in cols]
    print(f"| {c} | " + " | ".join(f"{x:.3f}" for x in vals) + " |")

print("\n## H1 table")
print(pd.read_csv(RES / "h1_early_look_val.csv").round(3).to_string(index=False))

print("\n## Largest off-diagonal confusions (row-normalised)")
for mod in [reps.get("Best pretrained CNN"), reps.get("Best transformer"), "custom_cnn", reps.get("Best classical")]:
    if mod is None or not (RES / "confusion_val" / f"{mod}.csv").exists():
        continue
    cm = pd.read_csv(RES / "confusion_val" / f"{mod}.csv", index_col=0)
    a = cm.values.copy()
    np.fill_diagonal(a, 0)
    top = np.dstack(np.unravel_index(np.argsort(-a.ravel())[:5], a.shape))[0]
    print(mod, "; ".join(f"{cm.index[i]} -> {cm.columns[j]} {a[i, j]:.3f}" for i, j in top))

print("\n## Learning curves")
for r in ["custom_cnn", "resnet50", "resnet50_noweight", "convnext_tiny", "vit_small", "swin_tiny"]:
    p = RES / "logs" / f"{r}.csv"
    if not p.exists():
        continue
    lg = pd.read_csv(p)
    b = lg.val_macro_f1.idxmax()
    last = lg.iloc[-1]
    print(f"{r}: best val F1 {lg.val_macro_f1[b]:.3f} @ ep {int(lg.epoch[b])}/{len(lg)}; last ep train F1 {last.train_macro_f1:.3f} "
          f"val F1 {last.val_macro_f1:.3f} (gap {last.train_macro_f1 - last.val_macro_f1:+.3f}); val F1 @ ep5 {lg.val_macro_f1[4]:.3f}; "
          f"min val loss {lg.val_loss.min():.3f} @ ep {int(lg.epoch[lg.val_loss.idxmin()])}, last val loss {last.val_loss:.3f}")

if (m.model == "resnet50_noweight").any():
    print("\n## Class-weight ablation (ResNet-50)")
    a = m.set_index("model").loc[["resnet50", "resnet50_noweight"], ["accuracy", "macro_f1", "balanced_accuracy"]]
    print(a.round(3))
    for c in ["Cigar-Shaped Smooth", "Disturbed", "Round Smooth", "Unbarred Loose Spiral"]:
        w = pc[(pc.model == "resnet50") & (pc["class"] == c)].iloc[0]
        n = pc[(pc.model == "resnet50_noweight") & (pc["class"] == c)].iloc[0]
        print(f"{c}: recall {w.recall:.3f} (weighted) vs {n.recall:.3f} (unweighted); precision {w.precision:.3f} vs {n.precision:.3f}")

print("\n## GPU hours")
tot = 0.0
for p in sorted((RES / "runs").glob("*.json")):
    r = json.load(open(p))
    tot += r["train_time_s"]
    print(p.stem, r["train_time_s"], r["gpu"], "restarts", r.get("restarts"))
print(f"total training {tot:.0f} s = {tot / 3600:.2f} GPU-h (training loops only)")
