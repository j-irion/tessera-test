import unittest

from evaluate_biomassters_three_month_kd_bins import validate_metrics


class ThreeMonthKdBinsTest(unittest.TestCase):
    def test_requires_teacher_only_matching_training_and_months(self):
        info = {"method": "teacher_only_mse", "teacher": "dofa", "budget": "random10", "train_chips": 653,
                "train_observations": 1959, "seed": 234, "training_months": [6, 7, 8], "evaluation_month": 6}
        validate_metrics(info, "dofa", "random10", 653)
        with self.assertRaises(ValueError): validate_metrics(info, "ssl4eo", "random10", 653)
        info["evaluation_month"] = 7
        with self.assertRaises(ValueError): validate_metrics(info, "dofa", "random10", 653)


if __name__ == "__main__":
    unittest.main()
