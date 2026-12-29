import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import summarize_residual_boxplots as summary


class ResidualBoxplotSummaryTest(unittest.TestCase):
    def test_full_data_outputs_match_saved_means_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with patch.object(summary, "OUT", out):
                summary.main()
                with self.assertRaises(FileExistsError): summary.main()
            self.assertTrue((out / "residual_vs_gt_biomass_tables.pdf").is_file())
            for kind, models in (("teacher", 5), ("student", 6)):
                for budget in ("full", "random10"):
                    self.assertTrue((out / f"{kind}_{budget}_residual_values.png").is_file())
                with (out / f"{kind}_residual_by_gt_bin_wide.csv").open() as f:
                    wide = list(csv.reader(f))
                self.assertEqual(len(wide), 1 + models * 2 * 6)
            with (out / "residual_boxplot_summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 88)
            with (summary.ROOT / "results/biomassters_student_residuals_01/student_bias_summary.csv").open() as f:
                expected = {(r["training_budget"], r["student"], r["reference_bin_mg_ha"]): float(r["under_percent"]) for r in csv.DictReader(f)}
            for r in rows:
                if r["kind"] == "student":
                    key = (r["training_budget"], r["model"], r["gt_bin_mg_ha"])
                    self.assertAlmostEqual(float(r["under_percent"]), expected[key], places=10)

    def test_pixel_total(self):
        group = [(r["pixels"], r["exact_mean_residual"]) for r in summary.load_group("teacher", "full", "ssl4eo")[0]]
        self.assertEqual(sum(p for p, _ in group), 181731328)


if __name__ == "__main__": unittest.main()
