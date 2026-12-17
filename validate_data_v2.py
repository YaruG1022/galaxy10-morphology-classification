"""Independent checks for data preparation v2 (neighbor-group repair of the v1 split).

Prepared with Claude Code assistance. Recomputes the neighbor links with a declination sweep
instead of a KD-tree, then checks recorded hashes, the raw checksum, exclusions, complete and
disjoint membership, per-class counts, that no linked group spans partitions, that every
change from v1 is recorded and explained, and that the assignment is reproduced from data v1
and the seed. Writes metadata/data_v2/validation_report.json.
"""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

import prepare_split_v2 as v2

SPLITS = v2.SPLITS


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sweep_pairs(ra, dec, pxscale, kept):
    """Same linking rule as prepare_split_v2, found by sorting on Dec and scanning a window."""
    half = v2.CUTOUT_PIXELS / 2 * pxscale
    rows = np.array(sorted(kept))
    rows = rows[np.argsort(dec[rows], kind="stable")]
    window = np.nanmax(half[rows]) / 3600.0
    sorted_dec = dec[rows]
    pairs = set()
    for p, i in enumerate(rows):
        end = np.searchsorted(sorted_dec, sorted_dec[p] + window, side="right")
        for j in rows[p + 1:end]:
            dra = (ra[i] - ra[j] + 180.0) % 360.0 - 180.0
            dx = abs(dra * np.cos(np.deg2rad((dec[i] + dec[j]) / 2))) * 3600.0
            dy = abs(dec[i] - dec[j]) * 3600.0
            h = max(half[i], half[j])
            if dx < h and dy < h:
                pairs.add(tuple(sorted((int(i), int(j)))))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Validate data preparation v2")
    parser.add_argument("--data", type=Path, default=Path("data/raw/Galaxy10_DECals_NoDuplicated.h5"))
    parser.add_argument("--base", type=Path, default=Path("metadata/data_v1"))
    parser.add_argument("--version", type=Path, default=Path("metadata/data_v2"))
    parser.add_argument("--output", type=Path, help="Keep the original validation record unchanged.")
    args = parser.parse_args()
    out = args.version
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    base_summary = json.loads((args.base / "summary.json").read_text(encoding="utf-8"))
    checks = {}

    checks["all_recorded_hashes_match"] = (
        all(v2.digest_file(out / name) == h for name, h in summary["artifact_sha256"].items())
        and v2.digest_file(out / "sample_manifest.csv") == summary["manifest_sha256"]
        and v2.digest_file(args.base / "summary.json") == summary["base_summary_sha256"]
        and all(v2.digest_file(args.base / name) == h for name, h in base_summary["artifact_sha256"].items()))
    checks["raw_md5_matches"] = v2.digest_file(args.data, "md5") == summary["raw_md5"] == base_summary["raw_md5"]
    with h5py.File(args.data, "r") as f:
        labels = f["ans"][:].astype(int)
        ra, dec, pxscale = (f[key][:].astype(float) for key in ("ra", "dec", "pxscale"))
    n = len(labels)

    m1 = read_csv(args.base / "sample_manifest.csv")
    m2 = read_csv(out / "sample_manifest.csv")
    same_cols = ("original_index", "label", "included", "exclusion_reason",
                 "redshift_missing", "redshift_negative", "redshift_zero")
    checks["manifest_rows_match_raw"] = (len(m2) == n and [int(r["original_index"]) for r in m2] == list(range(n))
                                         and all(int(r["label"]) == labels[i] for i, r in enumerate(m2)))
    checks["exclusions_and_flags_unchanged_from_v1"] = all(
        a[c] == b[c] for a, b in zip(m1, m2) for c in same_cols) and len(m1) == len(m2)
    base = {i: r["split"] for i, r in enumerate(m1) if r["included"] == "1"}
    assignment = {i: r["split"] for i, r in enumerate(m2) if r["included"] == "1"}
    kept = sorted(assignment)
    indices = {name: json.loads((out / f"{name}_indices.json").read_text(encoding="utf-8")) for name in SPLITS}
    flat = [i for name in SPLITS for i in indices[name]]
    checks["complete_disjoint_membership"] = (
        all(indices[name] == sorted(set(indices[name])) for name in SPLITS)
        and len(flat) == len(set(flat)) == len(kept) and set(flat) == set(kept) == set(base)
        and all(assignment[i] == name for name in SPLITS for i in indices[name])
        and all(r["split"] == "excluded" for r in m2 if r["included"] != "1"))
    counts = {name: np.bincount(labels[indices[name]], minlength=10).tolist() for name in SPLITS}
    checks["class_counts_equal_v1"] = all(
        counts[name] == base_summary["split"][name]["class_counts"] == summary["split"][name]["class_counts"]
        for name in SPLITS)

    pairs = sweep_pairs(ra, dec, pxscale, kept)
    recorded = {(int(r["index_a"]), int(r["index_b"])) for r in read_csv(out / "neighbor_pairs.csv")}
    checks["neighbor_pairs_reproduced"] = pairs == recorded and len(pairs) == summary["neighbor_pairs"]
    checks["neighbor_pairs_crossing_splits"] = sum(assignment[i] != assignment[j] for i, j in pairs)
    candidates = [(int(r["index_a"]), int(r["index_b"])) for r in read_csv(args.base / "duplicate_candidates.csv")]
    kept_candidates = [(i, j) for i, j in candidates if i in assignment and j in assignment]
    checks["v1_candidate_pairs_crossing_splits"] = sum(assignment[i] != assignment[j] for i, j in kept_candidates)

    find = v2.component_finder(n, sorted(pairs) + kept_candidates)
    members = {}
    for i in kept:
        members.setdefault(find(i), []).append(i)
    groups = list(members.values())
    checks["groups_spanning_splits"] = sum(len({assignment[i] for i in g}) > 1 for g in groups)
    checks["manifest_group_ids_match"] = all(int(m2[i]["group_id"]) == find(i) for i in kept)

    changes = {int(r["original_index"]): r for r in read_csv(out / "changes_from_v1.csv")}
    differ = {i for i in kept if assignment[i] != base[i]}
    spanning_v1 = {i for g in groups if len({base[j] for j in g}) > 1 for i in g}
    grouped = {i for g in groups if len(g) > 1 for i in g}
    checks["changes_recorded_exactly"] = (
        set(changes) == differ
        and all(changes[i]["split_v1"] == base[i] and changes[i]["split_v2"] == assignment[i] for i in differ))
    checks["changes_explained"] = all(
        (r["reason"] == "neighbor group consolidated" and i in spanning_v1)
        or (r["reason"] == "quota restored" and i not in grouped) for i, r in changes.items())
    reproduced, _ = v2.repair(labels, base, groups, summary["seed"])
    checks["assignment_reproduced_from_v1_and_seed"] = reproduced == assignment

    # False == 0 in Python. Require booleans to pass, and violation counts to be zero.
    passed = all(v is True if isinstance(v, bool) else v == 0 for v in checks.values())
    report = {"raw_count": n, "retained": len(kept), "excluded": n - len(kept),
              "split_counts": {name: len(indices[name]) for name in SPLITS},
              "neighbor_pairs_checked": len(pairs), "v1_candidate_pairs_checked": len(kept_candidates),
              "multi_sample_groups": sum(len(g) > 1 for g in groups),
              "rows_changed_from_v1": len(differ), **checks, "all_checks_passed": passed,
              "validation_script_sha256": v2.digest_file(Path(__file__))}
    target = args.output or out / "validation_report.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    v2.dump_json(target, report)
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("Data v2 validation FAILED")


if __name__ == "__main__":
    main()
