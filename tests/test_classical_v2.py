"""Small synthetic-only checks for grouped CV and the one-use evaluation gate."""

import contextlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_metadata_v2 as metadata
import evaluate_classical_v2 as evaluation
import train_classical_v2 as training


def synthetic_rows(start, size, metadata=True):
    rng = np.random.default_rng(start)
    ids = np.arange(start, start + size)
    x = rng.normal(size=(size, 1818)).astype(np.float32)
    x[:5, 0] = np.nan
    meta = rng.normal(size=(size, 2)) if metadata else None
    return training.Rows(ids, x, ids % 10, ids // 2, meta)


class ClassicalV2Tests(unittest.TestCase):
    def test_duplicate_split_and_neighbor_crossing_rejected(self):
        assignment = {10: ("train", 10), 31: ("validation", 31)}
        training.check_membership({"train": [10], "validation": [31]}, assignment)
        with self.assertRaises(ValueError):
            training.check_membership({"train": [10], "validation": [10]}, assignment)
        with self.assertRaises(ValueError):
            training.check_membership({"train": [10]}, assignment)
        assignment[31] = ("validation", 10)
        with self.assertRaisesRegex(ValueError, "spans splits"):
            training.check_membership({"train": [10], "validation": [31]}, assignment)

    def test_folds_cover_rows_once_preprocessing_ignores_held_values(self):
        rows = synthetic_rows(0, 200)
        folds = list(training.split_folds(rows))
        self.assertEqual(len(folds), 5)
        np.testing.assert_array_equal(np.sort(np.concatenate([j for _, j in folds])), rows.ids)
        for i, j in folds:
            self.assertFalse(set(rows.groups[i]).intersection(rows.groups[j]))
        fit, held = (rows.take(idx) for idx in folds[0])
        with threadpool_limits(limits=1):
            _, (x, _), (m, _) = training.design(fit, held)
            held.X[:] = 1e6
            held.metadata[:] = 1e6
            _, (x2, _), (m2, _) = training.design(fit, held)
        self.assertEqual(x.shape, (len(fit.ids), 118))
        self.assertEqual(m.shape, (len(fit.ids), 120))
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(m, m2)

    def test_macro_f1_selection_and_tie_policy(self):
        scores = [{name: [0.5] * len(grid) for name, grid in training.GRID.items()} for _ in range(5)]
        scores[0]["logreg"][-1] = 0.9
        selected = training.select(scores)
        self.assertEqual(selected["logreg"]["params"], {"C": 10})
        self.assertEqual(selected["knn"]["params"], training.GRID["knn"][0])
        scores[0]["knn"][0] = float("nan")
        with self.assertRaises(ValueError):
            training.select(scores)

    def test_gate_rejects_changed_inputs_and_wrong_labels(self):
        rows = synthetic_rows(0, 100)
        good = np.eye(10)[rows.y]
        bad = np.roll(good, 1, axis=1)
        self.assertFalse(evaluation.compare(rows.y, good, bad)["passed"])
        with TemporaryDirectory() as folder:
            out = Path(folder)
            with self.assertRaisesRegex(ValueError, "without --confirm-test"):
                evaluation.evaluate(out, confirm_test=True)
            path = out / "validation_predictions.csv"
            training.publish(path, training.prediction_csv(rows, good))
            with self.assertRaises(FileExistsError):
                training.publish(path, training.prediction_csv(rows, bad))
            with self.assertRaises(ValueError):
                evaluation.verify_predictions(path, rows.take(np.arange(99, -1, -1)), 1.0)
            gate = {"passed": True, "artifact_sha256": {"config": "a"}, "tolerance": 0.01,
                    "models": {k: evaluation.compare(rows.y, good, good) for k in training.GRID}}
            training.save_json(out / evaluation.GATE, gate)
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                evaluation.require_gate(out, {"config": "b"})

    def test_metadata_comparison_matches_depth_when_main_uses_six(self):
        train = synthetic_rows(0, 200)
        val = synthetic_rows(200, 50)
        choices = {"xgboost": {"params": {"max_depth": 6}},
                   training.ABLATION: {"params": {"max_depth": 4}}}
        predictions = {training.ABLATION: np.eye(10)[val.y]}
        artifacts = ({"config.json": "synthetic"}, choices, predictions)
        with (TemporaryDirectory() as folder, patch.object(training, "ROOT", Path(folder)),
              patch.object(training, "OUTPUT", Path(folder)),
              patch.object(metadata, "check_artifacts", return_value=artifacts),
              patch.object(training, "load_rows", return_value={"train": train, "validation": val}) as load,
              patch.object(training, "fit_model") as fit,
              patch.object(training, "probabilities", return_value=np.eye(10)[(val.y + 1) % 10])):
            for k in range(1, 6):
                training.save_json(Path(folder) / f"fold_{k}.json", {
                    "scores": {"xgboost": [0.5, 0.8], training.ABLATION: [0.6]}})
            result = metadata.compare()
            load.assert_called_once_with(("train", "validation"))
            fit.assert_called_once()
            self.assertEqual(fit.call_args.args[:2], ("xgboost", {"max_depth": 4}))
            self.assertEqual(fit.call_args.args[2].shape[1], 118)
            self.assertEqual(result["xgboost"]["cv_mean"], 0.5)
            self.assertEqual(result["validation_macro_f1_gain"], 1.0)

    def test_synthetic_end_to_end_resumption_gate_and_test_lock(self):
        # Never load project data, including when testing the explicit confirmation path.
        data = {"train": synthetic_rows(0, 200), "validation": synthetic_rows(200, 50),
                "test": synthetic_rows(300, 50, metadata=False)}
        requests = []

        def read_rows(parts=("train", "validation")):
            requests.append(parts)
            return {k: data[k] for k in parts}

        build = training.classifier

        def small_classifier(name, params):
            model = build(name, params)
            if hasattr(model, "n_estimators"):
                model.set_params(n_estimators=3)
            return model

        grid = {k: v[:1] for k, v in training.GRID.items()}
        with (TemporaryDirectory() as folder, patch.object(training, "load_rows", read_rows),
              patch.object(training, "configuration", return_value={"synthetic": True}),
              patch.object(training, "classifier", small_classifier), patch.object(training, "GRID", grid),
              contextlib.redirect_stdout(io.StringIO())):
            out = Path(folder)
            training.train(out, jobs=1)
            with patch.object(training, "fit_model", side_effect=AssertionError("unexpected refit")):
                training.train(out, jobs=1)
                with patch.object(training, "ROOT", out), patch.object(training, "OUTPUT", out):
                    matched = metadata.compare()
                    self.assertEqual(matched["max_depth"], 4)
                    self.assertEqual(matched["xgboost"]["validation"]["examples"], 50)
            self.assertTrue(evaluation.evaluate(out)["passed"])
            self.assertNotIn(("test",), requests)
            self.assertFalse(any(out.glob("*/test_*")))
            result = evaluation.evaluate(out, confirm_test=True)
            self.assertEqual(set(result), set(training.MAIN_MODELS))
            for model in training.MAIN_MODELS:
                predictions = out / model / "test_predictions.csv"
                evaluation.verify_predictions(predictions, data["test"], result[model]["macro_f1"])
            self.assertFalse((out / training.ABLATION / "test_predictions.csv").exists())
            with self.assertRaises(FileExistsError):
                evaluation.evaluate(out, confirm_test=True)
            self.assertEqual(requests.count(("test",)), 1)


if __name__ == "__main__":
    unittest.main()
