"""Data-quality scan: per-image pixel std and fraction of the modal value (finds blank / near-blank cutouts)."""
import numpy as np
import pandas as pd

from common import PROC, RES, load_splits, save_json

imgs = np.load(PROC / "images_u8.npy", mmap_mode="r")
labels = np.load(PROC / "labels.npy")
N = len(labels)
std = np.empty(N, np.float32)
modal = np.empty(N, np.float32)
for s in range(0, N, 500):
    b = np.asarray(imgs[s:s + 500]).reshape(min(500, N - s), -1)
    std[s:s + 500] = b.std(1)
    for k, row in enumerate(b):
        modal[s + k] = np.bincount(row, minlength=256).max() / row.size
sp = load_splits()
where = {i: k for k, v in sp.items() for i in v}
sus = np.where((std < 2) | (modal > 0.5))[0]
df = pd.DataFrame({"index": sus, "label": labels[sus], "pixel_std": std[sus], "modal_frac": modal[sus],
                   "split": [where.get(int(i), "dropped") for i in sus]})
df.to_csv(RES / "sanity" / "blank_images.csv", index=False)
q = np.percentile(std, [0.1, 1, 50])
save_json({"n_std_lt_2": int((std < 2).sum()), "n_modal_gt_0.5": int((modal > 0.5).sum()),
           "std_percentiles_0.1_1_50": q.tolist(), "suspicious": df.to_dict("records")}, RES / "sanity" / "blank_scan.json")
print(df.to_string(index=False))
print("pixel std percentiles 0.1/1/50:", q)
