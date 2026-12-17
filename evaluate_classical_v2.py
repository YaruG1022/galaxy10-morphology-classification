"""Refit the frozen classical v2 choices on training rows and check validation first.

Run without arguments to create the validation gate. A later --confirm-test
requires that gate, rechecks the refits, and refuses to repeat test evaluation.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

import train_classical_v2 as training


TOLERANCE = 0.01
GATE = "validation_gate.json"


def verify_predictions(path, rows, reported_f1):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != training.HEADER:
            raise ValueError(f"Unexpected prediction schema: {path}")
        table = np.array(list(reader), dtype=float)
    if (table.shape != (len(rows.ids), len(training.HEADER))
            or not np.array_equal(table[:, 0], rows.ids)
            or not np.array_equal(table[:, 1], rows.y)):
        raise ValueError(f"Prediction row IDs or labels do not match validation: {path}")
    p = table[:, 3:]
    if (not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1)
            or not np.array_equal(p.argmax(axis=1), table[:, 2])):
        raise ValueError(f"Invalid probabilities or predicted labels: {path}")
    observed = float(f1_score(rows.y, table[:, 2], average="macro"))
    if abs(observed - reported_f1) > 1e-12 or not np.isfinite(reported_f1):
        raise ValueError(f"Validation macro F1 differs from the stored predictions: {path}")
    return p


def check_artifacts(output, train, val):
    """Reconstruct the selection from the fold records and bind the gate to every input."""
    config = output / "config.json"
    if training.read_json(config) != training.configuration():
        raise ValueError("Training configuration, environment, data or code changed.")
    config_hash = training.digest(config)
    hashes = {"config.json": config_hash, "evaluator": training.digest(Path(__file__))}
    scores = []
    for n, (_, held) in enumerate(training.split_folds(train), 1):
        path = output / f"fold_{n}.json"
        record = training.read_json(path)
        if (record["config_sha256"] != config_hash or record["fold"] != n
                or record["held_rows"] != train.ids[held].tolist()):
            raise ValueError(f"CV partition or training configuration changed for fold {n}.")
        hashes[path.name] = training.digest(path)
        scores.append(record["scores"])
    selection = training.select(scores)
    if selection != training.read_json(output / "selection.json"):
        raise ValueError("Selected parameters disagree with the training-only CV.")
    hashes["selection.json"] = training.digest(output / "selection.json")
    predictions = {}
    for name, selected in selection.items():
        info = output / name / "validation_metrics.json"
        path = output / name / "validation_predictions.csv"
        record = training.read_json(info)
        if (record["model"] != name or record["config_sha256"] != config_hash
                or record["selection"] != selected or record["prediction_sha256"] != training.digest(path)):
            raise ValueError(f"Training records are inconsistent for {name}.")
        predictions[name] = verify_predictions(path, val, record["macro_f1"])
        hashes[f"{name}/{info.name}"] = training.digest(info)
        hashes[f"{name}/{path.name}"] = record["prediction_sha256"]
    return hashes, selection, predictions


def compare(labels, expected, actual):
    a, b = expected.argmax(axis=1), actual.argmax(axis=1)
    old = float(f1_score(labels, a, average="macro"))
    new = float(f1_score(labels, b, average="macro"))
    difference = abs(old - new)
    return {"training_validation_macro_f1": old, "refit_validation_macro_f1": new,
            "absolute_difference": difference, "argmax_agreement": float(np.mean(a == b)),
            "max_probability_difference": float(np.abs(expected - actual).max()),
            "passed": difference <= TOLERANCE}


def require_gate(output, hashes):
    path = output / GATE
    if not path.is_file():
        raise ValueError("Run evaluate_classical_v2.py without --confirm-test first.")
    gate = training.read_json(path)
    models = gate["models"]
    if (gate["artifact_sha256"] != hashes or gate["tolerance"] != TOLERANCE
            or set(models) != set(training.GRID) or gate["passed"] is not True
            or not all(m["passed"] is True and 0 <= m["absolute_difference"] <= TOLERANCE
                       for m in models.values())):
        raise ValueError("Validation gate failed or no longer matches the frozen artifacts.")
    return gate


def refuse_existing_test(output):
    if any(output.glob("test_*")) or any(output.glob("*/test_*")):
        raise FileExistsError("A test attempt or test artifact already exists. Refusing to overwrite.")


def evaluate(output, confirm_test=False):
    if confirm_test:
        refuse_existing_test(output)
        if not (output / GATE).is_file():
            raise ValueError("Run evaluate_classical_v2.py without --confirm-test first.")
    rows = training.load_rows()
    train, val = rows["train"], rows["validation"]
    hashes, selection, expected = check_artifacts(output, train, val)
    if confirm_test:
        require_gate(output, hashes)
    with threadpool_limits(limits=1):
        prep, image, extra = training.design(train, val)
        models, checks = {}, {}
        for name, selected in selection.items():
            X, Z = extra if name == training.ABLATION else image
            model = training.fit_model(name, selected["params"], X, train.y)
            checks[name] = compare(val.y, expected[name], training.probabilities(model, Z))
            print(f"{name}: validation macro F1 difference {checks[name]['absolute_difference']:.6f}",
                  flush=True)
            if confirm_test and name in training.MAIN_MODELS:
                models[name] = model
        gate = {"artifact_sha256": hashes, "tolerance": TOLERANCE, "models": checks,
                "passed": all(result["passed"] for result in checks.values())}
        if not confirm_test:
            training.save_json(output / GATE, gate)
        if not gate["passed"]:
            raise ValueError("Validation refit exceeded the macro F1 tolerance.")
        if not confirm_test:
            print("Validation gate passed. Held-out evaluation was not requested.")
            return gate

        # A test attempt is single-use, including an interrupted run. Never evaluate the ablation here.
        require_gate(output, hashes)
        refuse_existing_test(output)
        gate_hash = training.digest(output / GATE)
        with (output / "test_started.json").open("x", encoding="utf-8") as stream:
            json.dump({"validation_gate_sha256": gate_hash, "repeat_validation": checks}, stream, indent=2)
        test = training.load_rows(("test",))["test"]
        X_test = prep.transform(test.X)
        results = {}
        for name, model in models.items():
            p = training.probabilities(model, X_test)
            path = output / name / "test_predictions.csv"
            training.publish(path, training.prediction_csv(test, p))
            stats = {**training.metrics(test.y, p), "prediction_sha256": training.digest(path),
                     "validation_gate_sha256": gate_hash, "model": name}
            training.save_json(output / name / "test_metrics.json", stats)
            results[name] = stats
        training.save_json(output / "test_metrics.json", results)
        print(f"Evaluated {len(results)} frozen classifiers on {len(test.ids)} test rows.")
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=training.OUTPUT)
    parser.add_argument("--confirm-test", action="store_true", help="Use the validated choices once on held-out data")
    args = parser.parse_args()
    evaluate(args.output_dir.resolve(), args.confirm_test)
