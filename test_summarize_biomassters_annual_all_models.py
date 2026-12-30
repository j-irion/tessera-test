import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import summarize_biomassters_annual_all_models as summary
from summarize_biomassters_annual_all_models import OBSERVATIONS, pool


class AnnualModelPoolingTest(unittest.TestCase):
    def test_pools_squared_errors_and_validates_each_season(self):
        items = {}; reference = {}
        for season, observations in OBSERVATIONS.items():
            counts = [1, 1, 1, 1, observations * 256 * 256 - 4]
            items[season] = {"chip_count":2773, "observations":observations, "raw_five_bin_counts":counts,
                "raw_five_bin_squared_errors":[9.*n for n in counts], "pooled_pixel_rmse":3., "bin_rmse":[3.]*4}
            reference[season] = {"raw_five_bin_counts":list(counts)}
        result = pool(items, reference)
        self.assertEqual(result["bin_rmse"], [3.]*4)
        self.assertEqual(result["overall_pixel_rmse"], 3.)
        self.assertEqual(sum(result["counts"]), 30072*256*256)
        wrong = copy.deepcopy(items); wrong["spring"]["raw_five_bin_counts"][0] += 1
        with self.assertRaises(ValueError): pool(wrong, reference)
        wrong = copy.deepcopy(items); wrong["spring"]["bin_rmse"][0] = 4.
        with self.assertRaises(ValueError): pool(wrong, reference)
        wrong = copy.deepcopy(items)
        for season in OBSERVATIONS: wrong[season].update({"checkpoint":"best.pth", "checkpoint_epoch":1})
        wrong["spring"]["checkpoint_epoch"] = 2
        with self.assertRaises(ValueError): pool(wrong, reference)

    def test_summary_includes_completed_convnext(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(summary, "OUTPUT", Path(tmp) / "results.json"), contextlib.redirect_stdout(io.StringIO()):
            summary.main()
            result = json.loads(summary.OUTPUT.read_text())
        self.assertEqual(len(result["models"]), 17)
        convnext = next(row for row in result["models"] if row["model"] == "ConvNeXt-XL")
        self.assertAlmostEqual(convnext["overall_pixel_rmse"], 48.122595181767096)
        self.assertEqual(convnext["counts"], result["counts"])


if __name__ == "__main__": unittest.main()
