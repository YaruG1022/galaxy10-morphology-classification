"""Synthetic v2 predictions only. These tests never load the project's held-out data."""

import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_report_figures as report


def predictions(path, ids, truth, predicted):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(report.COLUMNS)
        for i, label, pred in zip(ids, truth, predicted, strict=True):
            writer.writerow([i, label, pred, *np.eye(10)[pred]])


def make_inputs(root):
    ids = 2 * report.LABELS
    truth = report.LABELS
    (root / "validation_indices.json").write_text(json.dumps(ids.tolist()))
    with (root / "sample_manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["original_index", "label", "included", "split"])
        writer.writerows([i, c, 1, "validation"] for i, c in zip(ids, truth, strict=True))
    for model in ("majority", *report.CLASSICAL):
        path = root / "classical_v2" / model
        path.mkdir(parents=True)
        pred = np.full_like(truth, 2) if model == "majority" else np.roll(truth, 1)
        predictions(path / "validation_predictions.csv", ids[::-1], truth[::-1], pred[::-1])
    for model in report.DEEP:
        for seed in report.SEEDS:
            run = Path(model) / f"seed_{seed}"
            path = root / "deep_v2" / run
            path.mkdir(parents=True)
            pred = np.roll(truth, 1) if seed == 42 else truth
            predictions(path / "validation_predictions.csv", ids, truth, pred)
            metrics = {"model": model, "seed": seed, "smoke_test": False, "trainable_parameters": 17,
                       "epochs_completed": 12, "epoch_compute_seconds": 60.0}
            (path / "validation_metrics.json").write_text(json.dumps(metrics))
            history = [{"epoch": i, "train_loss": 1 / i, "macro_f1": float(seed != 42) * min(i/12, 1)}
                       for i in range(1, 41)]
            (path / "history.json").write_text(json.dumps(history[:12]))
            long_run = root / "deep_v2_40" / run
            long_run.mkdir(parents=True)
            (long_run / "history.json").write_text(json.dumps(history))


class ReportTests(unittest.TestCase):
    def test_end_to_end_default_never_needs_test_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_inputs(root)
            out = report.generate(root, root, root / "report_v2", include_40=True)
            self.assertEqual(out.name, "validation")
            summary = report.read_json(out / "summary.json")
            self.assertEqual(len(summary["prediction_sha256"]), 21)
            self.assertEqual(summary["all_wrong"], 10)  # deep seed 42, no majority
            self.assertEqual(summary["all_correct"], 0)
            self.assertFalse(summary["h1_supported"])
            self.assertFalse(summary["criteria"]["T1"]["met"])
            self.assertTrue(summary["criteria"]["T2"]["met"])
            self.assertTrue(summary["criteria"]["T3"]["met"])
            with (out / "table1.csv").open() as stream:
                table = {r["model"]: r for r in csv.DictReader(stream)}
            self.assertEqual(len(table), 11)
            self.assertEqual(table["majority"]["roc_auc"], "")
            self.assertEqual(float(table["logreg"]["macro_f1"]), 0.)
            cnn = table["scratch_cnn"]
            # The ensemble is perfect but the mean across separate seeds is 2/3.
            self.assertAlmostEqual(float(cnn["macro_f1"]), 2 / 3)
            self.assertAlmostEqual(float(cnn["macro_f1_sd"]), np.std([0, 1, 1], ddof=1))
            with (out / "comparison_to_report.csv").open() as stream:
                self.assertEqual({r["metric"] for r in csv.DictReader(stream)}, {"macro_f1"})
            with (out / "validation_budgets.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 15)
            self.assertEqual(len(list(out.glob("figure*.png"))), 7)
            self.assertFalse((out.parent / "test").exists())

    def test_explicit_test_report_keeps_separate_validation_column(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_inputs(root)
            ids = 2 * report.LABELS + 1
            (root / "test_indices.json").write_text(json.dumps(ids.tolist()))
            with (root / "sample_manifest.csv").open("a", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows([i, c, 1, "test"] for i, c in zip(ids, report.LABELS, strict=True))
            for path in root.glob("**/validation_predictions.csv"):
                pred = np.full(10, 2) if path.parent.name == "majority" else report.LABELS
                predictions(path.with_name("test_predictions.csv"), ids, report.LABELS, pred)
            with patch.object(report, "make_figures"):
                out = report.generate(root, root, root / "report_v2", split="test")
            with (out / "table1.csv").open() as stream:
                rows = {r["model"]: r for r in csv.DictReader(stream)}
            self.assertEqual(float(rows["scratch_cnn"]["macro_f1"]), 1.)
            self.assertAlmostEqual(float(rows["scratch_cnn"]["validation_macro_f1"]), 2 / 3)
            self.assertEqual(report.read_json(out / "summary.json")["all_correct"], 10)
            self.assertFalse((out / "validation_budgets.csv").exists())
            # A stale test file with the right shape but old row identities is invalid.
            old_ids = root / "classical_v2/logreg/test_predictions.csv"
            predictions(old_ids, ids - 1, report.LABELS, report.LABELS)
            with self.assertRaisesRegex(ValueError, "original rows"):
                report.generate(root, root, root / "report_v2", split="test")

    def test_reject_incorrect_rows_labels_scores_or_predictions(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            ids = report.LABELS + 100
            truth = report.LABELS
            predictions(path, ids, truth, truth)
            with path.open() as stream:
                rows = list(csv.reader(stream))
            for column, value in [(0, "101"), (1, "1"), (2, "1"), (3, "inf"), (3, "0.2"), (4, "-1")]:
                with self.subTest(column=column, value=value):
                    changed = [r.copy() for r in rows]
                    changed[1][column] = value
                    with path.open("w", newline="") as stream:
                        csv.writer(stream).writerows(changed)
                    with self.assertRaises(ValueError):
                        report.score_predictions(path, ids, truth)

    def test_hypothesis_requires_both_gains_to_exceed_variation(self):
        scores = {m: (np.ones((10, 3)) * .6, np.ones((10, 3)) * .01) for m in report.PRETRAINED}
        for model in ("vit_small", "swin_tiny"):
            scores[model][0][:, 1] += .05
        scores["resnet50"][1][1, 1] = .06
        first, second = report.hypothesis(scores)
        self.assertAlmostEqual(first["delta"], .05)
        self.assertTrue(first["transformer_gain_exceeds_sd"])
        self.assertFalse(second["transformer_gain_exceeds_sd"])

    def test_patience_stops_on_ties_and_ignores_later_recovery(self):
        self.assertEqual(report.replay_early_stop([.4, .6, .6, .3, .5, .6, .95]), (.6, 6))
        self.assertEqual(report.replay_early_stop([.4, .6, .6, .7]), (.7, 4))


if __name__ == "__main__":
    unittest.main()
