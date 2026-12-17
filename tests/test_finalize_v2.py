"""Check coordinator ordering without launching training or consuming images."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import finalize_v2 as runner


class FinalizeTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.paths = {
            "ROOT": self.root, "CLASSICAL": self.root / "classical", "DEEP": self.root / "deep",
            "REPORT": self.root / "report", "PROTOCOL": self.root / "protocol.md",
        }
        settings = patch.multiple(runner, **self.paths)
        settings.start()
        self.addCleanup(settings.stop)
        for path in (runner.PROTOCOL, runner.ROOT / "make_report_figures.py",
                     runner.ROOT / "metadata/data_v2/summary.json", runner.CLASSICAL / "selection.json",
                     runner.REPORT / "validation/summary.json"):
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("{}")
        for directory in (runner.CLASSICAL, runner.DEEP):
            directory.mkdir(exist_ok=True)
            (directory / "validation_gate.json").write_text(json.dumps({"passed": True}))

    def run_cli(self, *args):
        with patch.object(sys, "argv", ["finalize_v2.py", *args]), patch.object(runner, "invoke") as call:
            runner.main()
        return [c.args[1:] for c in call.call_args_list]

    def test_default_validation_only(self):
        calls = self.run_cli()
        self.assertEqual(calls[-1], ("make_report_figures.py",))
        self.assertFalse(any("--confirm-test" in cmd for cmd in calls))
        self.assertTrue((runner.REPORT / "frozen_inputs.json").is_file())

    def test_confirm_both_validation_gates_first(self):
        calls = self.run_cli("--confirm-test")
        self.assertEqual(calls[1:3], [("evaluate_classical_v2.py",), ("evaluate_deep_v2.py",)])
        self.assertEqual(calls[-3:], [
            ("evaluate_classical_v2.py", "--confirm-test"),
            ("evaluate_deep_v2.py", "--confirm-test"),
            ("make_report_figures.py", "--split", "test")])

    def test_changed_protocol_and_failed_gate_block_test(self):
        self.run_cli()
        runner.PROTOCOL.write_text("updated")
        with self.assertRaisesRegex(ValueError, "Inputs changed"):
            self.run_cli("--confirm-test")
        (runner.DEEP / "validation_gate.json").write_text(json.dumps({"passed": False}))
        with self.assertRaisesRegex(RuntimeError, "Failed validation"):
            self.run_cli("--confirm-test")


if __name__ == "__main__":
    unittest.main()
