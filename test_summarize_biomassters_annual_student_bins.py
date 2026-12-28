import copy
import unittest

from summarize_biomassters_annual_student_bins import OBSERVATIONS, summarize


class AnnualStudentBinsTest(unittest.TestCase):
    def test_pooling_and_reference_checks(self):
        data = {"results": {}}; reference = {"results": {}}
        for season, observations in OBSERVATIONS.items():
            counts = [1, 1, 1, 1, observations * 256 * 256 - 4]
            item = {"method": "supervised", "training_scope": "year", "test_season": season, "chip_count": 2773,
                    "observations": observations, "raw_five_bin_counts": counts,
                    "raw_five_bin_squared_errors": [9. * n for n in counts], "checkpoint": "best.pth", "checkpoint_epoch": 35}
            data["results"][f"supervised_year_on_{season}"] = item
            reference["results"][f"teacher_{season}"] = {"raw_five_bin_counts": list(counts)}
        result = summarize(data, reference)
        self.assertEqual(result["test_observations"], 30072)
        self.assertEqual(result["test_pixels"], 30072 * 256 * 256)
        self.assertEqual(result["bin_rmse"], [3.] * 4)
        self.assertEqual(result["overall_pixel_rmse"], 3.)
        wrong = copy.deepcopy(data); wrong["results"]["supervised_year_on_spring"]["raw_five_bin_counts"][0] += 1
        with self.assertRaises(ValueError): summarize(wrong, reference)
        wrong = copy.deepcopy(data); wrong["results"]["supervised_year_on_spring"]["checkpoint_epoch"] = 1
        with self.assertRaises(ValueError): summarize(wrong, reference)


if __name__ == "__main__": unittest.main()
