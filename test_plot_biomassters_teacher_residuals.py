import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import plot_biomassters_teacher_residuals as plots


class TeacherResidualPlotTest(unittest.TestCase):
    def test_spring_plots_and_summary_preserve_existing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for budget in ("full", "random10"):
                folder = root / "spring" / budget; folder.mkdir(parents=True)
                data = {}; bins = []
                for i, label in enumerate(plots.LABELS):
                    data[f"truth_{i}"] = np.array([i*100., i*100.+5.]); data[f"residual_{i}"] = np.array([-1., 2.])
                    bins.append({"bin": label, "count": 2, "mean_residual": .5, "over_count": 1, "under_count": 1,
                                 "equal_count": 0, "sample_size": 2, "sample_residual_quantiles_05_25_50_75_95": [-1., -1., .5, 2., 2.]})
                np.savez(folder / "ssl4eo.npz", **data)
                (folder / "ssl4eo.json").write_text(json.dumps({"scope": "spring", "teacher": "ssl4eo", "training_budget": budget, "bins": bins}))
            with patch.object(plots, "OUTPUT", root), patch.object(plots, "MODELS", ("ssl4eo",)), patch.object(sys, "argv", ["plot", "spring"]):
                plots.main()
                for name in ("spring_residual_scatter.png", "spring_residual_scatter.pdf", "spring_residual_boxplots.png", "spring_residual_boxplots.pdf", "spring_bias_summary.csv"):
                    self.assertTrue((root / "figures" / name).is_file())
                with (root / "figures" / "spring_bias_summary.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 8)
                self.assertEqual(float(rows[0]["mean_residual_mg_ha"]), .5)
                self.assertEqual(float(rows[0]["sample_median_mg_ha"]), .5)
                with self.assertRaises(FileExistsError): plots.main()


if __name__ == "__main__": unittest.main()
