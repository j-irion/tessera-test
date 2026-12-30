from pathlib import Path
import unittest

import run_biomassters_matched_batch4_evaluations as ev


class Batch4EvaluationsTest(unittest.TestCase):
    def test_job_matrix_complete_and_unique(self):
        root = Path("/new")
        regular = ev.regular_jobs(root)
        self.assertEqual(len(regular), 89)
        self.assertEqual(len({j["id"] for j in regular}), 89)
        teachers = [j for j in regular if j["kind"] == "teacher"]
        self.assertEqual(len(teachers), 45)
        self.assertEqual(len([j for j in regular if j["kind"] == "student"]), 44)
        self.assertEqual(len(ev.special_jobs(root)), 18)
        self.assertEqual(len({j["id"] for j in ev.special_jobs(root)}), 18)

    def test_pooled_four_sums_exact_squared_errors(self):
        items = []
        for season in ev.SEASONS:
            items.append({"raw_five_bin_counts": [10, 10, 10, 10, 10],
                          "raw_five_bin_squared_errors": [100.0, 100.0, 100.0, 100.0, 100.0],
                          "chip_count": 2773})
        result = ev.pooled_four(items)
        self.assertEqual(result["counts"], [40, 40, 40, 80])
        self.assertAlmostEqual(result["pooled_pixel_rmse"], 10.0 ** 0.5)
        self.assertEqual(sum(result["raw_five_bin_counts"]), 200)


if __name__ == "__main__":
    unittest.main()
