"""Validate both suites, freeze their inputs, then optionally run one held-out pass."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
CLASSICAL = RUNS / "classical_v2"
DEEP = RUNS / "deep_v2"
REPORT = RUNS / "report_v2"
PROTOCOL = ROOT / "docs/FINAL_EVALUATION_PROTOCOL.md"


def invoke(python, script, *args):
    print(f"Running {script} {' '.join(args)}", flush=True)
    env = dict(os.environ, MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", MPLBACKEND="Agg")
    subprocess.run([str(python), "-u", str(ROOT / script), *args], env=env, cwd=ROOT, check=True)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    paths = [PROTOCOL, ROOT / "make_report_figures.py", ROOT / "metadata/data_v2/summary.json",
             CLASSICAL / "selection.json", REPORT / "validation/summary.json"]
    for folder in (CLASSICAL, DEEP):
        gate = folder / "validation_gate.json"
        if json.loads(gate.read_bytes()).get("passed") is not True:
            raise RuntimeError(f"Failed validation gate for {folder.name}")
        paths.append(gate)
    inputs = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}
    target = REPORT / "frozen_inputs.json"
    if target.exists():
        if json.loads(target.read_bytes()) != inputs:
            raise ValueError("Inputs changed since validation. Inspect the existing run.")
    else:
        with target.open("x", encoding="utf-8") as stream:
            json.dump(inputs, stream, indent=2)
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep-python", type=Path, default=Path(sys.executable),
                        help="Python executable with the CUDA build of PyTorch, if separate")
    parser.add_argument("--confirm-test", action="store_true",
                        help="Permit final scoring after BOTH validation gates have passed")
    args = parser.parse_args()
    python = sys.executable
    deep = args.deep_python.resolve(strict=True)
    if not PROTOCOL.is_file():
        parser.error("Missing the evaluation protocol.")
    if any((folder / "test_started.json").exists() or (folder / "test_metrics.json").exists()
           for folder in (CLASSICAL, DEEP)):
        parser.error("Test already attempted. Inspect existing outputs. Use make_report_figures.py to replot.")
    invoke(python, "validate_data_v2.py", "--output", "runs/data_v2/validation_report.json")
    invoke(python, "evaluate_classical_v2.py")
    invoke(deep, "evaluate_deep_v2.py")
    invoke(python, "make_report_figures.py")
    inputs = freeze()
    if args.confirm_test:
        for executable, script in ((python, "evaluate_classical_v2.py"), (deep, "evaluate_deep_v2.py")):
            if freeze() != inputs:
                raise ValueError("Frozen inputs changed during evaluation.")
            invoke(executable, script, "--confirm-test")
        invoke(python, "make_report_figures.py", "--split", "test")
    else:
        print("Validation complete. No held-out predictions requested.")


if __name__ == "__main__":
    main()
