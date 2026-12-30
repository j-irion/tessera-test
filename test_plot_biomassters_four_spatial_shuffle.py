import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt

import plot_biomassters_four_spatial_shuffle as plot


def synthetic(chip="chip"):
    def row(layout, pixels, sd_sum, patch_pixels, bin_id="b0_100"):
        return dict(chip_id=chip, layout=layout, bin_id=bin_id, pixels=pixels,
                    local_sd9_sum=sd_sum, pixels_ge100=patch_pixels)
    return [row("observed", 10, 30, 5), row("shuffled", 10, 50, 2),
            row("shuffled", 10, 70, 4), row("observed", 100, 999, 100, "b0_50")]


class FourShuffleTests(unittest.TestCase):
    def test_extract_and_plot(self):
        rows = plot.extract_rows(synthetic(), 3, 2)
        self.assertEqual([r["mean_local_sd9"] for r in rows], [3, 6])
        self.assertEqual([r["patch_ge100_percent"] for r in rows], [50, 30])
        self.assertEqual(rows[1]["bin_pixels"], 10)
        self.assertIn("234, chip_index, replicate", rows[1]["seed_provenance"])
        fig = plot.plot_rows(rows, 2)
        try:
            self.assertEqual([bar.get_height() for bar in fig.axes[0].patches], [3, 6])
            self.assertEqual([bar.get_height() for bar in fig.axes[1].patches], [50, 30])
            text = " ".join(t.get_text() for t in fig.texts)
            self.assertIn("8-connected", text)
            self.assertIn("0 ≤ biomass < 100", text)
            self.assertIn("descriptive null", text)
        finally:
            plt.close(fig)

    def test_mismatched_pixels_rejected_and_empty_bin_undefined(self):
        rows = synthetic()
        rows[1]["pixels"] = 9
        with self.assertRaises(ValueError):
            plot.extract_rows(rows, 0, 2)
        rows = synthetic()
        for row in rows[:3]:
            row.update(pixels=0, local_sd9_sum=0, pixels_ge100=0)
        result = plot.extract_rows(rows, 0, 2)
        self.assertTrue(all(r["mean_local_sd9"] != r["mean_local_sd9"] for r in result))

    def test_main_outputs_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "data/biomassters_dataset_structure_02/metadata.json"
            meta.parent.mkdir(parents=True)
            meta.write_text(json.dumps({"example_chips": ["a", "b", "c", "d"]}))
            out = root / "output"
            out.mkdir()
            calls = []
            def process(task):
                calls.append(task)
                return synthetic(task[0])
            argv = ["plot", "--project", str(root), "--output", str(out), "--permutations", "2"]
            with patch.object(sys, "argv", argv), patch.object(plot, "process_null_chip", side_effect=process):
                plot.main()
                with self.assertRaises(FileExistsError):
                    plot.main()
            self.assertEqual([task[2] for task in calls], [0, 1, 2, 3])
            self.assertTrue(all(task[3] == 2 for task in calls))
            self.assertEqual({p.suffix for p in out.iterdir()}, {".csv", ".png", ".pdf"})


if __name__ == "__main__":
    unittest.main()
