import math
import unittest

from evaluate_biomassters_3month_50pct import METHODS, summarize


class Spring50BinsTest(unittest.TestCase):
    def test_summary_uses_both_folds_and_sample_deviation(self):
        results = {}
        for method in METHODS:
            for budget, value in (("random50", 1.), ("random50_02", 3.)):
                results[f"{method}_{budget}"] = {"raw_five_bin_statistics": {"overall_rmse": value}, "bin_rmse": [value] * 4}
        out = summarize(results)
        for method in METHODS:
            self.assertEqual(out[method]["overall_mean"], 2.)
            self.assertAlmostEqual(out[method]["overall_sample_sd"], math.sqrt(2))
            self.assertEqual(out[method]["bin_mean"], [2.] * 4)


if __name__ == "__main__":
    unittest.main()
