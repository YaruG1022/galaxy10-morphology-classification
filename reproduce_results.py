"""Verify the December v2 package and regenerate tables and plots without training."""

import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import make_report_figures as figures


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "reproduction"
SPLIT = ROOT / "metadata/data_v2"
REFERENCE = ROOT / "docs/reproduction"
OUTPUT = ROOT / "runs/reproduced_v2"


def verify_inputs(package=PACKAGE):
    """Check the original bytes of each prediction file and training record."""
    hashes = {}
    for line in (package / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        if name in hashes:
            raise ValueError(f"Duplicate checksum for {name}")
        hashes[name] = digest

    # Inspect only files under inputs. Never use manifest entries as filesystem paths.
    files = {p.relative_to(package).as_posix(): p for p in (package / "inputs").rglob("*")
             if p.is_file()}
    if len(hashes) != 72 or hashes.keys() != files.keys():
        differences = sorted(hashes.keys() ^ files.keys())
        raise ValueError(f"Expected 72 archived inputs. Missing or unexpected files: {differences}")
    for name, path in files.items():
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Checksum mismatch for {name}")


def same_value(actual, expected):
    if actual == expected:
        return True
    try:
        return isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12)
    except ValueError:
        return False


def compare_table(generated, reference):
    """Allow negligible floating-point differences between platforms."""
    with generated.open(encoding="utf-8", newline="") as a, reference.open(encoding="utf-8", newline="") as b:
        for row, (actual, expected) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True), 1):
            if len(actual) != len(expected) or not all(map(same_value, actual, expected)):
                raise ValueError(f"{generated} differs from {reference} at row {row}")


def reproduce(output=OUTPUT):
    verify_inputs()
    print("Verified all 72 archived files.")
    validation = figures.generate(PACKAGE / "inputs", SPLIT, output, "validation")
    test = figures.generate(PACKAGE / "inputs", SPLIT, output, "test")
    compare_table(validation / "comparison_to_report.csv", REFERENCE / "validation_comparison.csv")
    for name in ("table1", "table2_h1", "per_class", "individual_runs", "comparison_to_report",
                 "costs", "jaccard"):
        compare_table(test / f"{name}.csv", REFERENCE / f"{name}.csv")
    summary = json.loads((test / "summary.json").read_bytes())
    recorded = json.loads((REFERENCE / "summary.json").read_bytes())
    for key in ("images", "deep_seeds", "prediction_sha256", "h1_supported", "all_wrong",
                "all_correct", "all_wrong_by_class"):
        if summary[key] != recorded[key]:
            raise ValueError(f"Test summary changed for {key}")
    print(f"Eight tables and test summary checks passed. Results saved in {output}")


if __name__ == "__main__":
    reproduce()
