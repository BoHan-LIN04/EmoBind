"""End-to-end regression tests against the reported precision of Table 4."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from examples import main_table as table
from reproduce import DATA, restore

# Order in each panel: independent, elimination, row normalization, hard, joint.
PANELS = (
    (
        "OpenBookQA",
        "Qwen2.5",
        332,
        159,
        [74.84, 94.03, 94.97, 95.18, 95.18],
        [21.94, 26.53, 26.66, 26.63, 26.63],
        [4.69, 3.08, 6.34],
    ),
    (
        "OpenBookQA",
        "Qwen3",
        332,
        248,
        [72.13, 90.86, 92.47, 94.35, 94.35],
        [14.92, 16.96, 17.10, 17.39, 17.39],
        [2.47, 1.20, 3.75],
    ),
    (
        "ARC-Easy",
        "Qwen2.5",
        784,
        118,
        [71.56, 89.55, 91.24, 92.09, 92.09],
        [10.82, 12.72, 12.83, 12.92, 12.92],
        [2.10, 1.40, 2.87],
    ),
    (
        "ARC-Easy",
        "Qwen3",
        784,
        286,
        [72.42, 91.61, 92.48, 94.29, 94.29],
        [10.80, 12.63, 12.65, 13.02, 13.02],
        [2.22, 1.49, 3.00],
    ),
)


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = table.run()

    def test_main_results(self):
        self.assertEqual(len(self.results["panels"]), len(PANELS))
        for row, (source, model, n, mixed, ids, nets, contrast) in zip(
            self.results["panels"], PANELS
        ):
            with self.subTest(benchmark=source, reader=model):
                self.assertEqual((row["benchmark"], row["reader"]), (source, model))
                self.assertEqual((row["triples"], row["mixed"]), (n, mixed))
                self.assertEqual(row["hard_disagreements"], 0)
                self.assertEqual(list(row["rules"]), list(table.RULES))
                for k, want in (("id", ids), ("net", nets)):
                    got = [v[k] for v in row["rules"].values()]
                    np.testing.assert_array_equal(np.round(got, 2), want)
                np.testing.assert_array_equal(
                    np.round([row["delta_net"], *row["ci"]], 2), contrast
                )
        self.assertAlmostEqual(self.results["mean_delta_id"], 21.24, places=2)
        self.assertAlmostEqual(self.results["mean_delta_net"], 2.87, places=2)

    def test_archive_sources_and_logs(self):
        directory = Path(__file__).resolve().parents[1] / "reproduction"
        index = json.loads((directory / "release_manifest.json").read_text())["files"]
        self.assertTrue(DATA.issubset(index))
        self.assertEqual(len(index) - len(DATA), 29)
        for file, expected in index.items():
            path = directory / file
            if file in DATA and not path.exists():
                continue
            self.assertFalse(path.is_symlink())
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, file)

    def test_wrong_archive_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            restore(table.INPUT)


if __name__ == "__main__":
    unittest.main()
