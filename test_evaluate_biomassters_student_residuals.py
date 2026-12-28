import copy
import math
import unittest

import numpy as np

from evaluate_biomassters_student_residuals import validate_result, validate_supervised


class StudentResidualTest(unittest.TestCase):
    def test_validate_supervised_metadata(self):
        info = {"method": "supervised_mse", "teacher": None, "budget": "random10", "train_chips": 653,
                "train_observations": 1959, "seed": 234, "training_months": [6, 7, 8], "evaluation_month": 6}
        validate_supervised(info, "random10", 653)
        with self.assertRaises(ValueError): validate_supervised({**info, "teacher": "dofa"}, "random10", 653)
        with self.assertRaises(ValueError): validate_supervised({**info, "train_observations": 653}, "random10", 653)

    def test_validate_counts_and_bin_rmse(self):
        counts = np.array([2, 3, 4, 5]); squared = counts * np.array([1., 4., 9., 16.])
        totals = np.array([counts, np.zeros(4), squared, np.ones(4), np.ones(4)])
        expected = {"counts": counts.tolist(), "bin_rmse": [1., 2., 3., 4.],
                    "raw_five_bin_statistics": {"overall_rmse": math.sqrt(squared.sum() / counts.sum())}}
        self.assertAlmostEqual(validate_result(totals, counts, expected), expected["raw_five_bin_statistics"]["overall_rmse"])
        with self.assertRaises(ValueError): validate_result(totals, counts + 1, expected)
        wrong = copy.deepcopy(expected); wrong["bin_rmse"][2] = 3.1
        with self.assertRaises(ValueError): validate_result(totals, counts, wrong)
        bad = totals.copy(); bad[3] = counts + 1
        with self.assertRaises(ValueError): validate_result(bad, counts, expected)


if __name__ == "__main__": unittest.main()
