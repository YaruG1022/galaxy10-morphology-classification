"""Step 3.1: inspect the HDF5 file and convert it to memory-mappable arrays."""
import time

import h5py
import numpy as np
import pandas as pd

from common import CLASS_NAMES, PROC, RAW_H5, save_json


def main():
    t0 = time.time()
    PROC.mkdir(parents=True, exist_ok=True)
    report = {}
    with h5py.File(RAW_H5, "r") as f:
        print("keys:", list(f.keys()))
        report["keys"] = {}
        for k in f.keys():
            print(f"  {k}: shape={f[k].shape} dtype={f[k].dtype}")
            report["keys"][k] = {"shape": list(f[k].shape), "dtype": str(f[k].dtype)}
        imgs = f["images"]
        N = imgs.shape[0]
        assert imgs.shape[1:] == (256, 256, 3), imgs.shape
        labels = np.asarray(f["ans"][:]).astype(np.int64)
        meta = {k: np.asarray(f[k][:]).astype(np.float64) for k in ["ra", "dec", "redshift", "pxscale"]}

        # chunked conversion into a memmap-able .npy
        out = np.lib.format.open_memmap(PROC / "images_u8.npy", mode="w+", dtype=np.uint8,
                                        shape=(N, 256, 256, 3))
        ch = 1000
        for s in range(0, N, ch):
            out[s:s + ch] = imgs[s:s + ch].astype(np.uint8)
        out.flush()
        del out

    report["N"] = int(N)
    counts = np.bincount(labels, minlength=10)
    report["class_counts"] = {CLASS_NAMES[c]: int(counts[c]) for c in range(10)}
    print("N =", N)
    for c in range(10):
        print(f"  {c} {CLASS_NAMES[c]:<26s} {counts[c]}")

    # metadata checks
    checks = {}
    for k, v in meta.items():
        d = {
            "nan": int(np.isnan(v).sum()),
            "inf": int(np.isinf(v).sum()),
            "negative": int((v < 0).sum()),
            "zero": int((v == 0).sum()),
            "placeholder_le_-99": int((v <= -99).sum()),
            "min": float(np.nanmin(v)),
            "max": float(np.nanmax(v)),
            "median": float(np.nanmedian(v)),
        }
        if k == "ra":
            d["out_of_range"] = int(((v < 0) | (v >= 360)).sum())
        if k == "dec":
            d["out_of_range"] = int(((v < -90) | (v > 90)).sum())
        if k == "pxscale":
            d["n_unique"] = int(len(np.unique(v)))
            vals, cnt = np.unique(np.round(v, 4), return_counts=True)
            d["top_values"] = {str(a): int(b) for a, b in sorted(zip(vals, cnt), key=lambda t: -t[1])[:5]}
        checks[k] = d
        print(k, d)
    report["metadata_checks"] = checks

    np.save(PROC / "labels.npy", labels)
    df = pd.DataFrame({"index": np.arange(N), "label": labels, **meta})
    df.to_csv(PROC / "meta.csv", index=False)
    report["runtime_s"] = round(time.time() - t0, 1)
    save_json(report, PROC / "inspect_report.json")
    print("done in", report["runtime_s"], "s")


if __name__ == "__main__":
    main()
