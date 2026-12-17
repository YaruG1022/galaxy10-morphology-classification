"""Replay validation from all 15 frozen best checkpoints before one test pass."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from deep_data import _read_splits, load_training_data
from deep_models import MODEL_NAMES, build_model
from run_deep_suite import LEARNING_RATES, SEEDS
from train_deep import (
    CHANNELS_LAST_MODELS, ROOT, normalize_batch, read_checkpoint, resolve_device,
    run_lock, validate, write_json, write_predictions,
)

SPLIT = ROOT / "metadata/data_v2"
RAW = ROOT / "data/raw/Galaxy10_DECals_NoDuplicated.h5"
CACHE = ROOT / "data/processed/deep_v2"
OUTPUT = ROOT / "runs/deep_v2"
MIN_AGREEMENT, MAX_DELTA = 0.9992, 0.004
BATCH = 32
SIZE = 224


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def preflight(output, split_id, device):
    """Fingerprint the inputs to both passes without consuming the held-out labels."""
    source_hashes = {name: digest(ROOT / name)
                     for name in ("train_deep.py", "deep_data.py", "deep_models.py")}
    files = {}
    for name in MODEL_NAMES:
        for seed in SEEDS:
            rel = Path(name) / f"seed_{seed}"
            path = output / rel
            cfg = read_json(path / "config.json")
            expected = {
                "split_id": split_id, "model": name, "seed": seed, "smoke_test": False,
                "batch_size": BATCH, "image_size": SIZE, "epochs": 12, "patience": 4,
                "lr": LEARNING_RATES[name], "weight_decay": 0.01, "code_sha256": source_hashes,
                "pretrained": name != "scratch_cnn", "no_pretrained": False,
            }
            wrong = [key for key, value in expected.items() if cfg.get(key) != value]
            if wrong:
                raise ValueError(f"{rel}: mismatched training configuration: {wrong}")
            metrics = read_json(path / "validation_metrics.json")
            history = read_json(path / "history.json")
            if (not 1 <= len(history) <= 12 or len(history) != metrics["epochs_completed"]
                    or metrics["split_id"] != split_id or metrics["examples"] != 2650
                    or metrics["epoch"] != max(history, key=lambda e: e["macro_f1"])["epoch"]
                    or (len(history) < 12 and len(history) - metrics["epoch"] < 4)):
                raise ValueError(f"{rel}: incomplete or inconsistent run")
            files[rel.as_posix()] = {f: digest(path / f) for f in (
                "config.json", "history.json", "validation_metrics.json",
                "validation_predictions.csv", "best.pt")}
    return {"files": files, "split_id": split_id, "source": source_hashes,
            "evaluator": digest(Path(__file__)), "device": str(device),
            "torch": str(torch.__version__), "min_agreement": MIN_AGREEMENT,
            "max_delta": MAX_DELTA}


def compare_validation(csv_path, result):
    probs, targets, rows = result
    saved = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)
    if (saved.shape != (len(rows), 13) or probs.shape != (len(rows), 10)
            or not np.array_equal(saved[:, 0], rows)
            or not np.array_equal(saved[:, 1], targets)
            or not np.array_equal(saved[:, 2], saved[:, 3:].argmax(axis=1))
            or not np.isfinite(saved).all() or not np.isfinite(probs).all()
            or (saved[:, 3:] < 0).any() or (saved[:, 3:] > 1).any()
            or not np.allclose(saved[:, 3:].sum(axis=1), 1, atol=1e-5)):
        raise ValueError(f"{csv_path}: invalid validation rows, labels or scores")
    agreement = float(np.mean(saved[:, 2] == probs.argmax(axis=1)))
    delta = float(np.abs(saved[:, 3:] - probs).max())
    return {"agreement": agreement, "max_probability_delta": delta,
            "passed": agreement >= MIN_AGREEMENT and delta <= MAX_DELTA}


def read_test(rows):
    """Only called after the validation gate and --confirm-test. No fitted statistics."""
    pixels = np.empty((len(rows), 3, SIZE, SIZE), dtype=np.uint8)
    with h5py.File(RAW, "r", rdcc_nbytes=128 * 1024**2, rdcc_nslots=10007) as f:
        images = f["images"]
        labels = f["ans"][rows].astype(np.int64)
        for pos, index in enumerate(rows):
            image = Image.fromarray(images[index]).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            pixels[pos] = np.asarray(image).transpose(2, 0, 1)
    return TensorDataset(torch.from_numpy(pixels), torch.from_numpy(labels), torch.from_numpy(rows))


def infer(path, loader, device):
    checkpoint = read_checkpoint(path / "best.pt")
    cfg = read_json(path / "config.json")
    if checkpoint["config"] != cfg or checkpoint["epoch"] != read_json(path / "validation_metrics.json")["epoch"]:
        raise ValueError(f"{path}: checkpoint does not match recorded settings or epoch")
    name = cfg["model"]
    bundle = build_model(name, pretrained=False, scratch_mean=cfg["mean"], scratch_std=cfg["std"])
    bundle.model.load_state_dict(checkpoint["model"], strict=True)
    cuda = device.type == "cuda"
    layout = torch.channels_last if cuda and name in CHANNELS_LAST_MODELS else torch.contiguous_format
    model = bundle.model.to(device, memory_format=layout)
    mean, std = [torch.tensor(cfg[key], dtype=torch.float32, device=device).view(1, 3, 1, 1)
                 for key in ("mean", "std")]

    def normalize(batch):
        return normalize_batch(batch, mean, std, device, layout)

    def autocast():
        return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda)

    return validate(model, loader, normalize, device, autocast, None)


def require_gate(gate, inputs):
    if (gate.get("inputs") != inputs or gate.get("passed") is not True
            or set(gate.get("checks", {})) != set(inputs["files"])
            or any(item.get("passed") is not True or not MIN_AGREEMENT <= item["agreement"] <= 1
                   or not 0 <= item["max_probability_delta"] <= MAX_DELTA
                   for item in gate["checks"].values())):
        raise ValueError("Validation replay is missing, failed or stale. Run validation first.")


def run(output, device, test):
    gate = output / "validation_gate.json"
    started = output / "test_started.json"
    summary_path = output / "test_metrics.json"
    if started.exists() or summary_path.exists():
        raise FileExistsError("Test attempt already recorded. Inspect the existing output before proceeding.")
    if test and not gate.is_file():
        raise ValueError("Run validation before requesting test predictions.")
    summary = read_json(SPLIT / "summary.json")
    splits, split_id = _read_splits(SPLIT, RAW, RAW.stat().st_size)
    if (digest(RAW, "md5") != summary["raw_md5"]
            or [len(splits[k]) for k in ("train", "validation", "test")] != [12359, 2650, 2646]):
        raise ValueError("Wrong Galaxy10 source or v2 split")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    inputs = preflight(output, split_id, device)
    section = "test" if test else "validation"
    if test:
        require_gate(read_json(gate), inputs)
        if any((output / rel / "test_predictions.csv").exists() for rel in inputs["files"]):
            raise FileExistsError("Partial test predictions exist. Check their provenance before continuing.")
        with started.open("x", encoding="utf-8") as stream:
            json.dump({"gate_sha256": digest(gate), "split_id": split_id}, stream)
        dataset = read_test(splits["test"])
    else:
        dataset = load_training_data(RAW, SPLIT, CACHE, SIZE).validation
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, pin_memory=device.type == "cuda")
    checks = {}
    predictions = {}
    for rel in inputs["files"]:
        run_path = output / rel
        metrics, result = infer(run_path, loader, device)
        if not np.array_equal(result[2], splits[section]):
            raise ValueError(f"{rel}: wrong row order")
        if test:
            checks[rel] = metrics
            predictions[rel] = result
        else:
            checks[rel] = compare_validation(run_path / "validation_predictions.csv", result)
        print(f"{rel} {section} macro F1 {metrics['macro_f1']:.6f}", flush=True)
    if not test:
        passed = all(c["passed"] for c in checks.values())
        write_json(gate, {"inputs": inputs, "checks": checks, "passed": passed})
        if not passed:
            raise RuntimeError("Validation replay failed. Test is blocked.")
        print("All 15 validation replays passed.")
        return
    for rel, values in predictions.items():
        target = output / rel / "test_predictions.csv"
        write_predictions(target, values)
        checks[rel]["prediction_sha256"] = digest(target)
    write_json(summary_path, {"gate_sha256": digest(gate), "split_id": split_id, "runs": checks})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--confirm-test", action="store_true")
    args = parser.parse_args()
    with run_lock(args.output_dir):
        run(args.output_dir, resolve_device(args.device), args.confirm_test)


if __name__ == "__main__":
    main()
