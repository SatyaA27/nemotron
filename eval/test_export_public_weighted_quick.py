from pathlib import Path
import tempfile
import unittest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_public_weighted_quick import (
    allocate_weighted_counts,
    export_weighted_quick,
)
from score_outputs import load_jsonl


class ExportPublicWeightedQuickTest(unittest.TestCase):
    def test_allocate_weighted_counts_preserves_total_and_order(self) -> None:
        counts = {"large": 80, "medium": 15, "small": 5}
        allocation = allocate_weighted_counts(counts, target_total=20)

        self.assertEqual(sum(allocation.values()), 20)
        self.assertGreater(allocation["large"], allocation["medium"])
        self.assertGreater(allocation["medium"], allocation["small"])
        self.assertGreaterEqual(allocation["small"], 1)

    def test_export_weighted_quick_writes_requested_rows(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "quick.jsonl"

            manifest = export_weighted_quick(
                repo_root=repo_root,
                output=output,
                target_total=20,
                seed=123,
            )
            rows = load_jsonl(output)

            self.assertEqual(len(rows), 20)
            self.assertEqual(manifest["rows_written"], 20)
            self.assertTrue(output.with_suffix(".manifest.json").is_file())
            self.assertTrue({"id", "category", "prompt", "answer"} <= rows[0].keys())


if __name__ == "__main__":
    unittest.main()
