"""Galaxy10 data preparation v2: neighbor-group repair of the frozen v1 split.

Prepared with Claude Code assistance; not independently reviewed by the team.

Data v1 screened sky pairs only within 5 arcsec. Galaxies a few tens of arcsec apart, mostly
members of the same merging system, appear in each other's 256 x 256 cutouts, and v1 allowed
such images to fall into different partitions. Data v2 keeps every v1 exclusion and almost
every v1 assignment. It links retained images when either centre lies inside the other's
cutout, moves each linked group into one partition, and restores the v1 per-class quotas by
moving the same number of ungrouped images of the same class the other way.

The raw HDF5 is opened read-only. Indices are ORIGINAL zero-based rows. No model is trained
and no learned statistic is fitted. Requires numpy, scipy and h5py.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform

import h5py
import numpy as np
import scipy
from scipy.spatial import cKDTree

SPLITS = ("train", "validation", "test")
CUTOUT_PIXELS = 256
SEED = 42


def dump_json(path, obj):
    """Same bytes as the data v1 records: two-space indent, UTF-8, CRLF line ends."""
    with Path(path).open("w", encoding="utf-8", newline="\r\n") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest_file(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows, fields):
    """Same CSV dialect as data v1 (csv module default, CRLF line ends)."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def half_widths(pxscale):
    """Cutout half-width in arcsec for every row: 128 px times the pixel scale."""
    return CUTOUT_PIXELS / 2 * pxscale


def tangent_offsets(ra, dec, i, j):
    """Absolute RA*cos(Dec) and Dec offsets in arcsec between rows i and j (small-angle)."""
    dra = (ra[i] - ra[j] + 180.0) % 360.0 - 180.0
    return abs(dra * np.cos(np.deg2rad((dec[i] + dec[j]) / 2))) * 3600.0, abs(dec[i] - dec[j]) * 3600.0


def linked(ra, dec, half, i, j):
    """True when either image centre lies inside the other image's cutout."""
    dx, dy = tangent_offsets(ra, dec, i, j)
    h = max(half[i], half[j])
    return dx < h and dy < h


def neighbor_pairs(ra, dec, pxscale, kept):
    """All retained pairs that satisfy `linked`, found with a KD-tree on unit vectors."""
    kept = np.asarray(sorted(kept))
    kept = kept[np.isfinite(ra[kept]) & np.isfinite(dec[kept])]
    a, d = np.deg2rad(ra[kept]), np.deg2rad(dec[kept])
    xyz = np.column_stack((np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)))
    half = half_widths(pxscale)
    search = np.sqrt(2) * np.nanmax(half[kept])  # circumscribed radius of the largest cutout
    chord = 2 * np.sin(np.deg2rad(search / 3600) / 2)
    result = []
    for x, y in cKDTree(xyz).query_pairs(chord, output_type="ndarray"):
        i, j = sorted((int(kept[x]), int(kept[y])))
        if linked(ra, dec, half, i, j):
            dx, dy = tangent_offsets(ra, dec, i, j)
            sep = np.rad2deg(2 * np.arcsin(min(1.0, np.linalg.norm(xyz[x] - xyz[y]) / 2))) * 3600
            result.append({"index_a": i, "index_b": j, "separation_arcsec": float(sep),
                           "offset_ra_arcsec": float(dx), "offset_dec_arcsec": float(dy),
                           "half_width_arcsec": float(max(half[i], half[j]))})
    return sorted(result, key=lambda r: (r["index_a"], r["index_b"]))


def component_finder(n, links):
    """Union-find over original rows; each root is the smallest row of its component."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in links:
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)
    return find


def repair(labels, base, groups, seed):
    """Move every group that spans partitions into one partition, then restore base quotas.

    A group goes to the partition that holds most of its members; ties prefer train, then
    validation, then test (the v1 tie order). Quotas are restored per class by moving randomly
    chosen ungrouped images (numpy default_rng(seed)) from partitions with a surplus to
    partitions with a deficit. Returns the new assignment and {row: (from, to, reason)}.
    """
    rng = np.random.default_rng(seed)
    assignment = dict(base)
    changes = {}
    rank = {name: k for k, name in enumerate(SPLITS)}
    for group in sorted(groups, key=min):
        names = [assignment[i] for i in group]
        if len(set(names)) < 2:
            continue
        target = max(SPLITS, key=lambda s: (names.count(s), -rank[s]))
        for i in group:
            if assignment[i] != target:
                changes[i] = (assignment[i], target, "neighbor group consolidated")
                assignment[i] = target
    grouped = {i for g in groups if len(g) > 1 for i in g}
    for c in range(10):
        count = {s: sum(1 for i, t in assignment.items() if labels[i] == c and t == s) for s in SPLITS}
        quota = {s: sum(1 for i, t in base.items() if labels[i] == c and t == s) for s in SPLITS}
        for src in SPLITS:
            for dst in SPLITS:
                k = min(count[src] - quota[src], quota[dst] - count[dst])
                if src == dst or k <= 0:
                    continue
                pool = sorted(i for i, t in assignment.items()
                              if t == src and labels[i] == c and i not in grouped and i not in changes)
                for i in sorted(int(x) for x in rng.choice(pool, size=k, replace=False)):
                    changes[i] = (src, dst, "quota restored")
                    assignment[i] = dst
                count[src] -= k
                count[dst] += k
        if count != quota:
            raise AssertionError(f"Quota mismatch for class {c}")
    return assignment, changes


def main():
    parser = argparse.ArgumentParser(description="Galaxy10 data preparation v2 (neighbor-group repair of v1)")
    parser.add_argument("--data", type=Path, default=Path("data/raw/Galaxy10_DECals_NoDuplicated.h5"))
    parser.add_argument("--base", type=Path, default=Path("metadata/data_v1"))
    parser.add_argument("--output", type=Path, default=Path("metadata/data_v2"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    out = args.output
    if (out / "summary.json").exists():
        raise FileExistsError("Data v2 is already frozen. Use a new version directory for any change.")

    base_summary = json.loads((args.base / "summary.json").read_text(encoding="utf-8"))
    for name, expected in base_summary["artifact_sha256"].items():
        if digest_file(args.base / name) != expected:
            raise ValueError(f"Base artifact differs from its recorded hash: {name}")
    if digest_file(args.data, "md5") != base_summary["raw_md5"]:
        raise ValueError("Raw file does not match the verified source checksum")
    with h5py.File(args.data, "r") as f:
        labels = f["ans"][:].astype(int)
        ra, dec, pxscale = (f[key][:].astype(float) for key in ("ra", "dec", "pxscale"))
    n = len(labels)

    manifest = read_csv(args.base / "sample_manifest.csv")
    if [int(r["original_index"]) for r in manifest] != list(range(n)):
        raise ValueError("Base manifest rows are not the raw rows in order")
    if any(int(r["label"]) != labels[i] for i, r in enumerate(manifest)):
        raise ValueError("Base manifest labels differ from the raw labels")
    base = {i: r["split"] for i, r in enumerate(manifest) if r["included"] == "1"}
    for name in SPLITS:
        recorded = json.loads((args.base / f"{name}_indices.json").read_text(encoding="utf-8"))
        if sorted(recorded) != sorted(i for i, s in base.items() if s == name):
            raise ValueError(f"Base {name} indices disagree with the base manifest")
    kept = sorted(base)

    pairs = neighbor_pairs(ra, dec, pxscale, kept)
    links = [(r["index_a"], r["index_b"]) for r in pairs]
    candidates = [(int(r["index_a"]), int(r["index_b"])) for r in read_csv(args.base / "duplicate_candidates.csv")]
    links += [(i, j) for i, j in candidates if i in base and j in base]
    find = component_finder(n, links)
    members = {}
    for i in kept:
        members.setdefault(find(i), []).append(i)
    groups = list(members.values())

    assignment, changes = repair(labels, base, groups, args.seed)

    if sorted(assignment) != kept:
        raise AssertionError("Assignment does not cover the retained rows exactly")
    if any(len({assignment[i] for i in g}) > 1 for g in groups):
        raise AssertionError("A neighbor group still spans partitions")
    actual = {}
    for name in SPLITS:
        indices = sorted(i for i, s in assignment.items() if s == name)
        counts = np.bincount(labels[indices], minlength=10).tolist()
        if counts != base_summary["split"][name]["class_counts"]:
            raise AssertionError(f"{name} class counts differ from data v1")
        actual[name] = {"count": len(indices), "fraction": len(indices) / len(kept), "class_counts": counts}

    out.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        dump_json(out / f"{name}_indices.json", sorted(i for i, s in assignment.items() if s == name))
    rows = []
    for i, r in enumerate(manifest):
        row = dict(r)
        if r["included"] == "1":
            row["group_id"] = find(i)
            row["split"] = assignment[i]
        rows.append(row)
    write_csv(out / "sample_manifest.csv", rows, list(manifest[0]))
    size = {root: len(m) for root, m in members.items()}
    write_csv(out / "neighbor_pairs.csv", [
        {"index_a": r["index_a"], "index_b": r["index_b"],
         "label_a": int(labels[r["index_a"]]), "label_b": int(labels[r["index_b"]]),
         "separation_arcsec": f"{r['separation_arcsec']:.3f}", "offset_ra_arcsec": f"{r['offset_ra_arcsec']:.3f}",
         "offset_dec_arcsec": f"{r['offset_dec_arcsec']:.3f}", "half_width_arcsec": f"{r['half_width_arcsec']:.3f}",
         "group_id": find(r["index_a"]), "split_v1_a": base[r["index_a"]], "split_v1_b": base[r["index_b"]],
         "split_v2": assignment[r["index_a"]]} for r in pairs],
        ["index_a", "index_b", "label_a", "label_b", "separation_arcsec", "offset_ra_arcsec", "offset_dec_arcsec",
         "half_width_arcsec", "group_id", "split_v1_a", "split_v1_b", "split_v2"])
    write_csv(out / "changes_from_v1.csv", [
        {"original_index": i, "label": int(labels[i]), "group_id": find(i), "group_size": size[find(i)],
         "split_v1": src, "split_v2": dst, "reason": reason} for i, (src, dst, reason) in sorted(changes.items())],
        ["original_index", "label", "group_id", "group_size", "split_v1", "split_v2", "reason"])

    sizes = [len(g) for g in groups]
    moved_train = sum(1 for i in changes if (base[i] == "train") != (assignment[i] == "train"))
    file_hashes = {p.name: digest_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    summary = {
        "status": "data_preparation_v2_complete_with_documented_limits",
        "base_version": "data_v1",
        "base_summary_sha256": digest_file(args.base / "summary.json"),
        "seed": args.seed,
        "raw_count": n,
        "included_count": len(kept),
        "excluded_count": n - len(kept),
        "exclusions_unchanged_from_base": True,
        "included_class_counts": np.bincount(labels[kept], minlength=10).tolist(),
        "split": actual,
        "target_ratios": base_summary["target_ratios"],
        "linking_rule": ("Two retained images are linked when either image centre lies inside the other image's "
                         "256 x 256 cutout: both tangent-plane offsets (RA*cos Dec and Dec) are below the larger "
                         "half-width, 128 px times the pixel scale (33.5 arcsec at 0.262 arcsec/px, 67.1 arcsec at "
                         "0.524 arcsec/px). Data v1 candidate pairs are also linked. Groups are connected components."),
        "allocation": ("Start from the data v1 assignment. Move every group that spans partitions into the partition "
                       "holding most of its members (ties prefer train, validation, test). Restore the v1 per-class "
                       "counts by moving randomly chosen ungrouped images of the same class from partitions with a "
                       "surplus to partitions with a deficit (numpy default_rng(seed))."),
        "neighbor_pairs": len(pairs),
        "neighbor_pairs_crossing_base_split": sum(base[r["index_a"]] != base[r["index_b"]] for r in pairs),
        "multi_sample_groups": sum(s > 1 for s in sizes),
        "images_in_multi_sample_groups": sum(s for s in sizes if s > 1),
        "largest_group": max(sizes),
        "groups_crossing_base_split": sum(len({base[i] for i in g}) > 1 for g in groups),
        "neighbor_pairs_crossing_splits": 0,
        "rows_changed_from_base": len(changes),
        "rows_changed_by_reason": dict(Counter(reason for *_, reason in changes.values())),
        "training_rows_changed": moved_train,
        "original_index_convention": base_summary["original_index_convention"],
        "raw_md5": base_summary["raw_md5"],
        "manifest_sha256": digest_file(out / "sample_manifest.csv"),
        "artifact_sha256": file_hashes,
        "prepared_by": "Zijian Zhang with Claude Code assistance; not independently reviewed by the team",
        "script_sha256": digest_file(Path(__file__)),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "h5py": h5py.__version__},
        "remaining_limits": base_summary["remaining_limits"] + [
            "Neighbor links use catalogue centres and nominal cutout sizes. A source visible only near a cutout "
            "edge is not linked, and a link does not mean the two images show the same galaxy.",
            "Grouping is conservative: it removes no image and only constrains partition membership.",
            "Data v1 exploratory statistics and handcrafted-feature preprocessing were fitted on v1 training rows; "
            "refit training-only steps on the v2 training rows before use.",
        ],
        "no_training_statistics_fitted": True,
    }
    dump_json(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("included_count", "neighbor_pairs", "neighbor_pairs_crossing_base_split",
                                              "multi_sample_groups", "groups_crossing_base_split",
                                              "rows_changed_from_base", "rows_changed_by_reason",
                                              "training_rows_changed")}, indent=2))


if __name__ == "__main__":
    main()
