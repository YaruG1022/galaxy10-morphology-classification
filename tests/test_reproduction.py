"""Checks that run offline without the raw images or model weights."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import reproduce_results as replay


class ReproductionTests(unittest.TestCase):
    def test_archive_rebuilds_both_splits_without_rendering(self):
        with TemporaryDirectory() as folder, patch.object(replay.figures, "make_figures") as plot:
            out = Path(folder)
            replay.reproduce(out)
            self.assertEqual(plot.call_count, 2)
            for split, count in (("validation", 2650), ("test", 2646)):
                info = json.loads((out / split / "summary.json").read_bytes())
                self.assertEqual(info["images"], count)
                self.assertEqual(info["budget_40"], "Not included")

    def test_rejects_changed_or_missing_inputs(self):
        with TemporaryDirectory() as folder:
            package = Path(folder)
            path = package / "inputs"
            path.mkdir()
            checksums = []
            for index in range(72):
                name = path / str(index)
                name.write_bytes(b"")
                checksums.append(f"{sha256(b'').hexdigest()}  inputs/{index}")
            (package / "SHA256SUMS").write_text("\n".join(checksums), encoding="ascii")
            replay.verify_inputs(package)
            name.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                replay.verify_inputs(package)
            name.rename(path / "unexpected")
            with self.assertRaisesRegex(ValueError, "Missing or unexpected"):
                replay.verify_inputs(package)

    def test_compare_table_rejects_a_changed_score_or_label(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "actual.csv"
            expected = Path(folder) / "expected.csv"
            expected.write_text("class,recall\nMerging,0.9\n", encoding="utf-8")
            for row in ("Merging,0.8", "Disturbed,0.9"):
                target.write_text(f"class,recall\n{row}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "row 2"):
                    replay.compare_table(target, expected)


if __name__ == "__main__":
    unittest.main()
