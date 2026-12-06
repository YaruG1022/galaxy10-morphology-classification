"""Step 5: simplified hand-crafted galaxy-morphology features (20) + raw HOG (1764), and figures F4-F5.

All measures are SIMPLIFIED versions of the standard CAS / Gini-M20 definitions (no background
correction of A, no Petrosian apertures, single-pass segmentation).
"""
import argparse
import os
import time

import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from skimage.feature import hog
from skimage.transform import resize

from common import CLASS_NAMES, FEAT, FIG, PROC, load_splits, save_json

H = W = 256
YY, XX = np.mgrid[:H, :W].astype(np.float64)
CEN = (H - 1) / 2.0  # 127.5: the point np.rot90(.,2) rotates about
DISK24 = (YY - CEN) ** 2 + (XX - CEN) ** 2 <= 24 ** 2
CORNER_MASK = np.zeros((H, W), bool)
CORNER_MASK[:16, :16] = CORNER_MASK[:16, -16:] = CORNER_MASK[-16:, :16] = CORNER_MASK[-16:, -16:] = True
STRUCT8 = np.ones((3, 3), bool)

ASTRO_NAMES = [
    "r20", "r50", "r80", "concentration_C", "asymmetry_A", "smoothness_S", "gini_G", "M20",
    "axis_ratio_q", "seg_area_px",
    "color_inner_ch0_ratio", "color_inner_ch1_ratio", "color_inner_ch2_ratio",
    "color_outer_ch0_ratio", "color_outer_ch1_ratio", "color_outer_ch2_ratio",
    "color_inner_ch0_minus_ch1", "color_inner_ch1_minus_ch2",
    "color_outer_ch0_minus_ch1", "color_outer_ch1_minus_ch2",
]
DESCRIPTIONS = {
    "r20/r50/r80": "radius (px) from the flux-weighted centroid enclosing 20/50/80% of the positive flux in mask M",
    "concentration_C": "5 log10(r80/r20)",
    "asymmetry_A": "sum|x1 - R180(x1)| / (2 sum|x1|) over M union R180(M), rotated about the centroid",
    "smoothness_S": "sum_M max(x1 - box(x1),0) / sum_M max(x1,0), box width max(3, round(0.25 r50))",
    "gini_G": "Gini coefficient of |x1| in M",
    "M20": "log10(second moment of brightest pixels holding 20% of flux / total second moment)",
    "axis_ratio_q": "sqrt(l2/l1) of flux-weighted second moments in M",
    "seg_area_px": "number of pixels in M",
    "color_*_ratio": "channel mean (RGB, [0,1], not background subtracted) inside r<r50 (inner) or r50<=r<r80 "
                     "(outer), divided by the 3-channel mean of that region",
    "color_*_minus_*": "difference of raw channel means (not of the ratios) in the same region",
    "hog": "skimage HOG (9 orient., 8x8 px cells, 2x2 blocks) of the gray image rotated so the major axis is "
           "horizontal and resized to 64x64 -> 1764 values; PCA(50) is fitted on train inside the classical pipeline",
}


def rotation_sign():
    """Empirically find the sign so that ndi.rotate(img, sign*deg(theta)) puts the major axis horizontal."""
    th = np.deg2rad(30.0)
    u = (XX - CEN) * np.cos(th) + (YY - CEN) * np.sin(th)
    v = -(XX - CEN) * np.sin(th) + (YY - CEN) * np.cos(th)
    img = np.exp(-0.5 * ((u / 30) ** 2 + (v / 8) ** 2))
    t = moments_theta(img)[0]
    for sgn in (1, -1):
        r = ndi.rotate(img, sgn * np.degrees(t), reshape=False, order=1)
        t2, ixx, iyy = moments_theta(r)
        if abs(np.degrees(t2)) < 1.0 and ixx > iyy:
            return sgn
    raise RuntimeError("could not determine rotation sign")


def moments_theta(f):
    F = f.sum()
    yc, xc = (f * YY).sum() / F, (f * XX).sum() / F
    dx, dy = XX - xc, YY - yc
    ixx, iyy, ixy = (f * dx * dx).sum() / F, (f * dy * dy).sum() / F, (f * dx * dy).sum() / F
    return 0.5 * np.arctan2(2 * ixy, ixx - iyy), ixx, iyy


def features_one(img_u8, rot_sign):
    img = img_u8.astype(np.float64) / 255.0
    x = img.mean(2)
    corners = x[CORNER_MASK]
    b = np.median(corners)
    s_b = 1.4826 * np.median(np.abs(corners - b))
    noise_fb = 0
    if s_b <= 0:  # MAD can be 0 for very dark, quantised corners
        s_b = corners.std()
        noise_fb = 1
        if s_b <= 0:
            s_b = 1.0 / 765.0  # one quantisation step of the 3-channel mean
            noise_fb = 2
    x1 = x - b
    xs = ndi.uniform_filter(x1, 3)

    # segmentation
    cen = xs[112:144, 112:144]
    py, px = np.unravel_index(np.argmax(cen), cen.shape)
    py, px = py + 112, px + 112
    thr = xs > 2 * s_b
    seg_fb = 0
    if thr[py, px]:
        lab, _ = ndi.label(thr, structure=STRUCT8)
        M = lab == lab[py, px]
        if M.sum() < 20:
            seg_fb = 1
    else:
        seg_fb = 1
    if seg_fb:
        M = DISK24.copy()

    f = np.where(M, np.maximum(x1, 0), 0.0)
    F = f.sum()
    if F <= 0:  # degenerate: no positive flux in M
        f = np.where(M, np.abs(x1) + 1e-9, 0.0)
        F = f.sum()
    yc, xc = (f * YY).sum() / F, (f * XX).sum() / F
    dy, dx = YY - yc, XX - xc
    r = np.hypot(dy, dx)

    # radii and concentration
    rm, fm = r[M], f[M]
    o = np.argsort(rm)
    cs = np.cumsum(fm[o])
    rs = rm[o]

    def rad(p):
        return max(float(np.interp(p * cs[-1], cs, rs)), 0.5)

    r20, r50, r80 = rad(0.2), rad(0.5), rad(0.8)
    C = 5 * np.log10(r80 / r20)

    # asymmetry about the centroid
    shift = (CEN - yc, CEN - xc)
    x1s = ndi.shift(x1, shift, order=1, mode="constant", cval=0.0)
    Ms = ndi.shift(M.astype(np.float64), shift, order=1, mode="constant", cval=0.0) > 0.5
    R = x1s[::-1, ::-1]
    U = Ms | Ms[::-1, ::-1]
    den = 2 * np.abs(x1s[U]).sum()
    A = np.abs(x1s - R)[U].sum() / den if den > 0 else np.nan

    # smoothness
    wbox = max(3, int(round(0.25 * r50)))
    sm = ndi.uniform_filter(x1, wbox)
    S = np.maximum(x1 - sm, 0)[M].sum() / max(np.maximum(x1, 0)[M].sum(), 1e-12)

    # Gini
    v = np.sort(np.abs(x1[M]))
    n = len(v)
    i = np.arange(1, n + 1)
    G = ((2 * i - n - 1) * v).sum() / ((n - 1) * v.sum()) if n > 1 and v.sum() > 0 else np.nan

    # M20
    mi = fm * rm ** 2
    mtot = mi.sum()
    ob = np.argsort(-fm)
    csb = np.cumsum(fm[ob])
    k = int(np.searchsorted(csb, 0.2 * csb[-1])) + 1
    M20 = np.log10(max(mi[ob][:k].sum(), 1e-12) / mtot) if mtot > 0 else np.nan

    # shape
    ixx, iyy, ixy = (f * dx * dx).sum() / F, (f * dy * dy).sum() / F, (f * dx * dy).sum() / F
    l2, l1 = np.linalg.eigvalsh(np.array([[ixx, ixy], [ixy, iyy]]))
    q = np.sqrt(max(l2, 0) / l1) if l1 > 0 else np.nan
    theta = 0.5 * np.arctan2(2 * ixy, ixx - iyy)
    area = float(M.sum())

    # colour
    inner = r < max(r50, 1.0)
    outer = (r >= r50) & (r < max(r80, r50 + 1.5))
    mi_c = img[inner].mean(0)
    mo_c = img[outer].mean(0)
    ri = mi_c / (mi_c.mean() + 1e-6)
    ro = mo_c / (mo_c.mean() + 1e-6)
    col = [*ri, *ro, mi_c[0] - mi_c[1], mi_c[1] - mi_c[2], mo_c[0] - mo_c[1], mo_c[1] - mo_c[2]]

    astro = np.array([r20, r50, r80, C, A, S, G, M20, q, area, *col], dtype=np.float32)

    # HOG on the major-axis-aligned gray image
    xr = ndi.rotate(x, rot_sign * np.degrees(theta), reshape=False, order=1, mode="constant", cval=b)
    x64 = resize(xr, (64, 64), anti_aliasing=True, order=1)
    hg = hog(x64, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
    return astro, hg.astype(np.float32), theta, seg_fb, noise_fb


def run_chunk(path, lo, hi, rot_sign):
    imgs = np.load(path, mmap_mode="r")
    out = [features_one(np.asarray(imgs[i]), rot_sign) for i in range(lo, hi)]
    return lo, out


def extract(n_jobs):
    t0 = time.time()
    rot_sign = rotation_sign()
    print("rotation sign:", rot_sign)
    path = str(PROC / "images_u8.npy")
    N = np.load(path, mmap_mode="r").shape[0]
    chunks = [(s, min(s + 200, N)) for s in range(0, N, 200)]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_chunk)(path, a, b, rot_sign) for a, b in chunks)
    res.sort(key=lambda t: t[0])
    rows = [r for _, out in res for r in out]
    astro = np.stack([r[0] for r in rows])
    hogs = np.stack([r[1] for r in rows])
    theta = np.array([r[2] for r in rows], np.float32)
    seg_fb = np.array([r[3] for r in rows], np.int8)
    noise_fb = np.array([r[4] for r in rows], np.int8)
    runtime = time.time() - t0
    FEAT.mkdir(exist_ok=True)
    np.savez_compressed(FEAT / "handcrafted.npz", astro=astro, hog=hogs, index=np.arange(N), theta=theta,
                        seg_fallback=seg_fb, noise_fallback=noise_fb)
    save_json({"astro": ASTRO_NAMES, "hog_dim": int(hogs.shape[1]), "descriptions": DESCRIPTIONS},
              FEAT / "feature_names.json")
    info = {
        "N": int(N),
        "runtime_s": round(runtime, 1),
        "n_jobs": n_jobs,
        "rotation_sign": rot_sign,
        "segmentation_fallbacks": int(seg_fb.sum()),
        "noise_fallback_std": int((noise_fb == 1).sum()),
        "noise_fallback_floor": int((noise_fb == 2).sum()),
        "nan_counts": {n: int(np.isnan(astro[:, j]).sum()) for j, n in enumerate(ASTRO_NAMES)},
        "inf_counts": {n: int(np.isinf(astro[:, j]).sum()) for j, n in enumerate(ASTRO_NAMES)},
        "astro_medians": {n: float(np.nanmedian(astro[:, j])) for j, n in enumerate(ASTRO_NAMES)},
    }
    save_json(info, FEAT / "features_info.json")
    print(info)


def figures():
    import plotstyle as ps

    ps.apply()
    import matplotlib.pyplot as plt

    d = np.load(FEAT / "handcrafted.npz")
    astro = d["astro"]
    labels = np.load(PROC / "labels.npy")
    tr = np.array(load_splits()["train"])
    a, y = astro[tr], labels[tr]
    j = {n: ASTRO_NAMES.index(n) for n in ASTRO_NAMES}
    g, m20 = a[:, j["gini_G"]], a[:, j["M20"]]
    ok = np.isfinite(g) & np.isfinite(m20)
    xlo, xhi = np.percentile(m20[ok], [0.5, 99.5])
    ylo, yhi = np.percentile(g[ok], [0.5, 99.5])

    # F4 Gini vs M20, 2x5 small multiples
    fig, axes = plt.subplots(2, 5, figsize=(10.0, 4.6), sharex=True, sharey=True)
    for c, ax in enumerate(axes.ravel()):
        ax.scatter(m20[ok], g[ok], s=1.0, c=ps.GRAY_POINTS, linewidths=0, rasterized=True)
        sel = ok & (y == c)
        ax.scatter(m20[sel], g[sel], s=2.2, c=ps.S[0], linewidths=0, alpha=0.8, rasterized=True)
        ax.set_title(f"{CLASS_NAMES[c]}\n(n={sel.sum()})", fontsize=8, loc="left")
        ax.set_xlim(xhi, xlo)  # M20 axis reversed (Lotz et al. convention)
        ax.set_ylim(ylo, yhi)
    for ax in axes[1]:
        ax.set_xlabel("M20")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gini")
    fig.suptitle("Gini vs M20 on the training split (simplified measures); highlighted class in blue, others gray",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    ps.save(fig, FIG / "gini_m20.png")

    # F5 concentration / asymmetry / axis ratio per class
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 4.2), sharey=True)
    for ax, (n, lab) in zip(axes, [("concentration_C", "Concentration C = 5 log10(r80/r20)"),
                                   ("asymmetry_A", "Asymmetry A"), ("axis_ratio_q", "Axis ratio q = b/a")]):
        data = [a[(y == c) & np.isfinite(a[:, j[n]]), j[n]] for c in range(10)]
        bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color=ps.INK, linewidth=1.2),
                        whiskerprops=dict(color=ps.INK2, linewidth=0.8), capprops=dict(color=ps.INK2, linewidth=0.8),
                        boxprops=dict(linewidth=0.8, edgecolor=ps.INK2))
        for bx in bp["boxes"]:
            bx.set_facecolor("#b7d3f6")
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(np.arange(1, 11))
        ax.set_yticklabels(CLASS_NAMES)
    axes[0].invert_yaxis()  # shared y: invert once so Disturbed is on top
    fig.suptitle("Simplified morphology features per class (training split; whiskers 1.5 IQR, outliers hidden)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    ps.save(fig, FIG / "feature_boxplots.png")

    # medians table for the summary
    import pandas as pd

    med = pd.DataFrame({n: [np.nanmedian(a[y == c, j[n]]) for c in range(10)]
                        for n in ["concentration_C", "asymmetry_A", "axis_ratio_q", "gini_G", "M20"]},
                       index=CLASS_NAMES)
    med.to_csv(FEAT / "feature_medians_train.csv")
    print(med.round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args()
    if not args.figures_only:
        extract(args.n_jobs)
    figures()
