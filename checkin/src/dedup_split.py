"""Steps 3.2-3.3: duplicate check (sky position + perceptual hash), grouping, stratified grouped split."""
import time
from collections import defaultdict

import imagehash
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASS_NAMES, K, PROC, SEED, save_json

ARCSEC = np.pi / 180 / 3600


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def components(self, idx):
        comp = defaultdict(list)
        for i in idx:
            comp[self.find(i)].append(i)
        return comp


def phash_chunk(imgs_path, lo, hi):
    imgs = np.load(imgs_path, mmap_mode="r")
    out = np.empty(hi - lo, dtype=np.uint64)
    for j, i in enumerate(range(lo, hi)):
        g = Image.fromarray(np.asarray(imgs[i])).convert("L").resize((64, 64), Image.LANCZOS)
        h = imagehash.phash(g)  # 8x8 = 64-bit
        bits = h.hash.flatten()
        v = 0
        for b in bits:
            v = (v << 1) | int(b)
        out[j] = np.uint64(v)
    return out


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--hash-rule", choices=["require-sky", "plan"], default="require-sky",
                    help="plan: hash<=2 alone means same object (literal plan); require-sky: hash<=2 AND sep<30\"")
    args = ap.parse_args()
    t0 = time.time()
    meta = pd.read_csv(PROC / "meta.csv")
    labels = np.load(PROC / "labels.npy")
    N = len(labels)
    rep = {"N_loaded": int(N)}

    # ---------- sky positions ----------
    ra = np.deg2rad(meta["ra"].values)
    dec = np.deg2rad(meta["dec"].values)
    xyz = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)
    chord30 = 2 * np.sin(30 * ARCSEC / 2)
    tree = cKDTree(xyz)
    pairs = tree.query_pairs(chord30, output_type="ndarray")
    if len(pairs):
        chord = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
        sep = 2 * np.arcsin(np.clip(chord / 2, 0, 1)) / ARCSEC
    else:
        sep = np.zeros(0)
    rep["sky_pairs_below_arcsec"] = {str(t): int((sep < t).sum()) for t in [1, 3, 10, 30]}
    print("sky pairs:", rep["sky_pairs_below_arcsec"])

    # ---------- perceptual hash ----------
    th = time.time()
    chunks = [(s, min(s + 500, N)) for s in range(0, N, 500)]
    res = Parallel(n_jobs=-1)(delayed(phash_chunk)(str(PROC / "images_u8.npy"), a, b) for a, b in chunks)
    hashes = np.concatenate(res)
    np.save(PROC / "phash_u64.npy", hashes)
    hpairs, hdist = [], []
    for s in range(0, N, 1024):
        blk = hashes[s:s + 1024]
        d = np.bitwise_count(blk[:, None] ^ hashes[None, :])  # (b, N) Hamming distances
        ii, jj = np.nonzero(d <= 2)
        ii = ii + s
        keep = jj > ii
        hpairs.append(np.stack([ii[keep], jj[keep]], 1))
        hdist.append(d[ii[keep] - s, jj[keep]])
    hpairs = np.concatenate(hpairs) if hpairs else np.zeros((0, 2), int)
    hdist = np.concatenate(hdist) if hdist else np.zeros(0, int)
    rep["hash_pairs_dist_le_2"] = int(len(hpairs))
    rep["hash_pairs_by_dist"] = {str(k): int((hdist == k).sum()) for k in [0, 1, 2]}
    rep["hash_runtime_s"] = round(time.time() - th, 1)
    print("hash pairs <=2:", rep["hash_pairs_dist_le_2"], rep["hash_pairs_by_dist"])

    # sky separation of hash pairs (diagnostic: are hash matches also sky matches?)
    hsep = np.zeros(0)
    if len(hpairs):
        ch = np.linalg.norm(xyz[hpairs[:, 0]] - xyz[hpairs[:, 1]], axis=1)
        hsep = 2 * np.arcsin(np.clip(ch / 2, 0, 1)) / ARCSEC
        rep["hash_pairs_with_sky_sep_lt_30arcsec"] = int((hsep < 30).sum())
        rep["hash_pairs_detail"] = [
            {"i": int(a), "j": int(b), "hamming": int(d), "sep_arcsec": round(float(s_), 2),
             "label_i": int(labels[a]), "label_j": int(labels[b])}
            for (a, b), d, s_ in zip(hpairs[:200], hdist[:200], hsep[:200])
        ]

    # pixel similarity of hash pairs (diagnostic)
    if len(hpairs):
        imgs_ = np.load(PROC / "images_u8.npy", mmap_mode="r")
        pc = np.array([np.corrcoef(np.asarray(imgs_[a], np.float32).ravel(),
                                   np.asarray(imgs_[b], np.float32).ravel())[0, 1] for a, b in hpairs])
        rep["hash_pairs_pixel_corr"] = {"min": float(pc.min()), "median": float(np.median(pc)), "max": float(pc.max()),
                                        "n_gt_0.95": int((pc > 0.95).sum())}
        rep["hash_pairs_label_agreement"] = float(np.mean(labels[hpairs[:, 0]] == labels[hpairs[:, 1]]))
        rep["hash_pairs_median_sky_sep_deg"] = float(np.median(hsep) / 3600)

    def apply_rule(hash_pairs_used):
        same = UF(N)
        same_pairs = [tuple(p) for p in pairs[sep < 1]] + [tuple(p) for p in hash_pairs_used]
        for a, b in same_pairs:
            same.union(a, b)
        dropped, conflicts = [], []
        involved = sorted(set(i for p in same_pairs for i in p))
        comps = same.components(involved)
        for root, members in comps.items():
            if len(members) < 2:
                continue
            members = sorted(members)
            labs = labels[members]
            if len(set(labs.tolist())) == 1:
                dropped.extend(members[1:])
            else:
                dropped.extend(members)
                conflicts.append({"indices": [int(m) for m in members], "labels": [int(l) for l in labs]})
        n_groups = int(sum(1 for m in comps.values() if len(m) > 1))
        return sorted(set(int(d) for d in dropped)), conflicts, n_groups

    # ---------- rule ----------
    # Literal plan rule: (sep < 1") OR (hash <= 2) => same object. Reported for reference.
    lit_dropped, lit_conf, _ = apply_rule(hpairs)
    rep["literal_plan_rule"] = {"would_drop": len(lit_dropped), "label_conflict_groups": len(lit_conf)}
    # Applied rule (DEVIATION, see summary): a hash match only counts as the same object when the two
    # images are also within 30" on the sky. In this file every hash pair is >30" apart (median ~55 deg)
    # and no pair is pixel-similar, i.e. the hash matches are collisions between different galaxies.
    if args.hash_rule == "plan":
        h_used = hpairs
    else:
        h_used = hpairs[hsep < 30] if len(hpairs) else hpairs
    rep["hash_rule_applied"] = args.hash_rule
    rep["hash_pairs_used_as_same_object"] = int(len(h_used))
    dropped, conflicts, n_same = apply_rule(h_used)
    rep["n_same_object_groups"] = n_same
    rep["n_dropped"] = len(dropped)
    rep["dropped_indices"] = dropped
    rep["label_conflicts"] = conflicts
    print("literal rule would drop:", len(lit_dropped), "| applied rule", args.hash_rule, "drops:", len(dropped),
          "label conflicts:", len(conflicts))

    # ---------- groups (all pairs < 30 arcsec, plus hash links that were used as same-object links) ----------
    grp = UF(N)
    for a, b in pairs:
        grp.union(a, b)
    for a, b in h_used:
        grp.union(a, b)
    keep_idx = np.array(sorted(set(range(N)) - set(dropped)))
    group_id = np.array([grp.find(i) for i in keep_idx])
    gsizes = pd.Series(group_id).value_counts()
    rep["n_kept"] = int(len(keep_idx))
    rep["n_groups"] = int(len(gsizes))
    rep["n_multi_member_groups"] = int((gsizes > 1).sum())
    rep["n_images_in_multi_member_groups"] = int(gsizes[gsizes > 1].sum())
    rep["max_group_size"] = int(gsizes.max())
    print("groups:", rep["n_groups"], "multi-member:", rep["n_multi_member_groups"], "max size", rep["max_group_size"])

    # ---------- split ----------
    y = labels[keep_idx]
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold = np.full(len(keep_idx), -1)
    for f, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, group_id)):
        fold[te] = f
    assert (fold >= 0).all()
    split = {
        "train": keep_idx[fold <= 13].tolist(),
        "val": keep_idx[(fold >= 14) & (fold <= 16)].tolist(),
        "test": keep_idx[fold >= 17].tolist(),
    }
    split = {k: [int(i) for i in v] for k, v in split.items()}
    save_json(split, PROC / "splits.json")
    tab = pd.DataFrame({s: np.bincount(labels[v], minlength=K) for s, v in split.items()}, index=CLASS_NAMES)
    tab.loc["Total"] = tab.sum()
    tab.to_csv(PROC / "split_counts.csv")
    print(tab)
    rep["split_sizes"] = {k: len(v) for k, v in split.items()}
    rep["split_fractions"] = {k: round(len(v) / len(keep_idx), 4) for k, v in split.items()}
    # check groups never straddle splits
    gid = dict(zip(keep_idx.tolist(), group_id.tolist()))
    gs = {s: set(gid[i] for i in v) for s, v in split.items()}
    rep["groups_straddling_splits"] = int(len((gs["train"] & gs["val"]) | (gs["train"] & gs["test"]) | (gs["val"] & gs["test"])))

    # ---------- class weights ----------
    ntr = np.bincount(labels[split["train"]], minlength=K)
    w = len(split["train"]) / (K * ntr)
    save_json({"class_names": CLASS_NAMES, "train_counts": ntr.tolist(), "weights": w.round(6).tolist()},
              PROC / "class_weights.json")
    rep["class_weights"] = dict(zip(CLASS_NAMES, w.round(4).tolist()))
    print("class weights:", rep["class_weights"])

    # ---------- training-split channel mean/std (for the scratch CNN) ----------
    imgs = np.load(PROC / "images_u8.npy", mmap_mode="r")
    tr = np.array(split["train"])
    s1 = np.zeros(3)
    s2 = np.zeros(3)
    n = 0
    for s in range(0, len(tr), 500):
        blk = np.asarray(imgs[np.sort(tr[s:s + 500])], dtype=np.float64) / 255.0
        s1 += blk.sum((0, 1, 2))
        s2 += (blk ** 2).sum((0, 1, 2))
        n += blk.shape[0] * blk.shape[1] * blk.shape[2]
    mean = s1 / n
    std = np.sqrt(s2 / n - mean ** 2)
    save_json({"mean": mean.tolist(), "std": std.tolist()}, PROC / "train_stats.json")
    print("train channel mean/std:", mean, std)

    np.save(PROC / "group_ids.npy", np.stack([keep_idx, group_id], 1))
    rep["runtime_s"] = round(time.time() - t0, 1)
    save_json(rep, PROC / "dup_report.json")
    print("done in", rep["runtime_s"], "s")


if __name__ == "__main__":
    main()
