"""An NPU's rows keep a platform section of their own in the model pages."""
import os
import tempfile
import unittest

from update_results import _platforms_match, find_results_table, group_by_platform, merge_results

HEADER = (
    "| Platform | Framework | Compile (s) | Inference (ms) | Latency (ms) | Training (ms) | Loss |\n"
    "|----------|-----------|:-----------:|:--------------:|:------------:|:-------------:|:----:|\n"
)


def page(rows):
    return "# Model\n\n## Results\n\n" + HEADER + "".join(r + "\n" for r in rows) + "\nNotes.\n"


def sections(path):
    with open(path) as f:
        _, _, _, rows, after = find_results_table(f.read())
    assert after.strip() == "Notes."
    return [(name, len(rows)) for name, rows in group_by_platform(rows)]


class MergeTest(unittest.TestCase):
    def merge(self, existing, new, platform):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "Model.md")
            with open(path, "w") as f:
                f.write(page(existing))
            self.assertTrue(merge_results(path, new, platform))
            return sections(path)

    def test_npu_rows_keep_their_section(self):
        existing = [
            "| AMD Radeon 780M | pytorch | 1 | 2 | 3 | 4 | 5 |",
            "| | candle | 1 | 2 | 3 | 4 | 5 |",
            "| Apple M2 | mlx | 1 | 2 | 3 | 4 | 5 |",
        ]
        new = [
            "| | ggml | ✗ | ✗ | ✗ | ✗ | |",
            "| Radeon 780M Graphics | meganeura | 1 | 2 | 3 | 4 | 5 |",
            "| | pytorch | 1 | 2 | 3 | 4 | 5 |",
            "| NPU: AMD NPU1 (XDNA) + AMD Ryzen 7 7840HS | npu | 1 | 2 | 3 | — | 5 |",
        ]
        self.assertEqual(self.merge(existing, new, "AMD Radeon 780M"), [
            ("AMD Radeon 780M", 3),
            ("Apple M2", 1),
            ("NPU: AMD NPU1 (XDNA) + AMD Ryzen 7 7840HS", 1),
        ])

    def test_npu_only_run_leaves_the_gpu_section(self):
        existing = [
            "| Apple M2 | mlx | 1 | 2 | 3 | 4 | 5 |",
            "| NPU: Apple Neural Engine (M2) | npu | 9 | 9 | 9 | — | 5 |",
        ]
        new = ["| NPU: Apple Neural Engine (M2) | npu | 1 | 2 | 3 | — | 5 |"]
        self.assertEqual(self.merge(existing, new, "Apple M2"), [
            ("Apple M2", 1),
            ("NPU: Apple Neural Engine (M2)", 1),
        ])

    def test_npu_names_never_match_others(self):
        self.assertFalse(_platforms_match("NPU: Apple Neural Engine (M2)", "Apple M2"))
        self.assertFalse(_platforms_match("AMD Ryzen 7 7840HS", "NPU: AMD NPU1 + AMD Ryzen 7 7840HS"))
        self.assertTrue(_platforms_match("NPU: AMD NPU1 (XDNA)", "NPU: AMD NPU1 (XDNA)"))


if __name__ == "__main__":
    unittest.main()
