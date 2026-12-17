"""Fast offline tests for the validation replay, locked test and v2 cache."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import evaluate_deep_v2 as ev
import run_deep_suite as suite
from train_deep import parse_args, write_predictions


class DeepEvaluationTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)

    def test_optional_budget_launches_fresh_training_for_all_seeds(self):
        source = self.base / "synthetic.h5"
        source.touch()
        for patience in (0, 4):
            output = self.base / f"study_{patience}"
            argv = ["run_deep_suite.py", "--epochs", "40", "--patience", str(patience),
                    "--output-dir", str(output), "--data-path", str(source)]
            with (patch.object(sys, "argv", argv), patch.object(suite, "_read_splits", return_value=({}, "v2")),
                  patch.object(suite.subprocess, "run") as launch, patch("builtins.print")):
                suite.main()
            self.assertEqual(launch.call_count, 15)
            seen = set()
            for call in launch.call_args_list:
                command = call.args[0]
                self.assertEqual(Path(command[2]).name, "train_deep.py")
                with patch.object(sys, "argv", command[2:]):
                    args = parse_args()
                self.assertEqual((args.epochs, args.patience, args.resume), (40, patience, False))
                self.assertEqual(args.output_dir, output / args.model / f"seed_{args.seed}")
                self.assertEqual(args.lr, suite.LEARNING_RATES[args.model])
                seen.add((args.model, args.seed))
            self.assertEqual(seen, {(m, s) for m in suite.LEARNING_RATES for s in (42, 123, 2026)})

    def test_failure_or_changed_inputs_cannot_pass(self):
        inputs = {"files": {"a": "hash"}}
        record = {"agreement": 1., "max_probability_delta": 0., "passed": True}
        gate = {"inputs": inputs, "checks": {"a": record}, "passed": True}
        ev.require_gate(gate, inputs)
        for changed in ({"passed": False}, {"checks": {}}, {"inputs": {"files": {"a": "other"}}},
                        {"checks": {"a": {**record, "max_probability_delta": .005}}}):
            with self.assertRaises(ValueError):
                ev.require_gate({**gate, **changed}, inputs)

    def test_test_data_never_read_without_pass_or_after_start(self):
        with patch.object(ev, "read_test") as read:
            with self.assertRaises(ValueError):
                ev.run(self.base, torch.device("cpu"), True)
            (self.base / "test_started.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                ev.run(self.base, torch.device("cpu"), True)
            read.assert_not_called()

    def test_saved_predictions_checked_by_row_and_probability(self):
        path = self.base / "predictions.csv"
        y = np.array([0, 1, 2])
        ids = np.array([4, 9, 33])
        p = np.eye(10)[y]
        write_predictions(path, (p, y, ids))
        self.assertTrue(ev.compare_validation(path, (p, y, ids))["passed"])
        with self.assertRaises(ValueError):
            ev.compare_validation(path, (p, y, ids[::-1]))
        changed = p.copy()
        changed[0, :2] = [.994, .006]
        self.assertFalse(ev.compare_validation(path, (changed, y, ids))["passed"])
        self.assertFalse(ev.compare_validation(path, (p[::-1], y, ids))["passed"])

    def test_read_test_is_in_original_order_and_bilinear(self):
        fake = self.base / "raw.h5"
        with h5py.File(fake, "w") as f:
            images = np.zeros((7, 32, 32, 3), np.uint8)
            images[1, :, :, 2] = 111
            images[5, :, :, 0] = 222
            f["images"] = images
            f["ans"] = np.arange(7)
        with patch.object(ev, "RAW", fake):
            data = ev.read_test(np.array([1, 5]))
        self.assertEqual(tuple(data[0][0].shape), (3, 224, 224))
        self.assertTrue((data[0][0][2] == 111).all())
        self.assertTrue((data[1][0][0] == 222).all())
        self.assertEqual((int(data[1][1]), int(data[1][2])), (5, 5))

    def test_checkpoint_replay_on_tiny_synthetic_batch(self):
        cfg = {"model": "scratch_cnn", "mean": [0.1] * 3, "std": [0.2] * 3}
        (self.base / "config.json").write_text(json.dumps(cfg))
        (self.base / "validation_metrics.json").write_text('{"epoch": 3}')
        model = ev.build_model("scratch_cnn", pretrained=False, scratch_mean=cfg["mean"],
                               scratch_std=cfg["std"]).model
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": 3}, self.base / "best.pt")
        ids = torch.arange(4)
        images = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
        loader = DataLoader(TensorDataset(images, ids, ids + 20), batch_size=2)
        metrics, result = ev.infer(self.base, loader, torch.device("cpu"))
        self.assertEqual(metrics["examples"], 4)
        np.testing.assert_array_equal(result[2], [20, 21, 22, 23])
        np.testing.assert_allclose(result[0].sum(1), 1, atol=1e-6)
        (self.base / "validation_metrics.json").write_text('{"epoch": 4}')
        with self.assertRaises(ValueError):
            ev.infer(self.base, loader, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
