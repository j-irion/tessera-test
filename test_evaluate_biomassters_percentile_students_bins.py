import unittest

from evaluate_biomassters_percentile_students_bins import validate_supervised


class PercentileBinsTest(unittest.TestCase):
    def test_requires_supervised_matching_subset_and_months(self):
        info = {"method": "supervised_mse", "teacher": None, "budget": "p75_145", "train_chips": 670,
                "train_observations": 2010, "seed": 234, "training_months": [6, 7, 8], "evaluation_month": 6}
        validate_supervised(info, "p75_145", 670)
        info["teacher"] = "dofa"
        with self.assertRaises(ValueError): validate_supervised(info, "p75_145", 670)
        info["teacher"] = None; info["evaluation_month"] = 7
        with self.assertRaises(ValueError): validate_supervised(info, "p75_145", 670)


if __name__ == "__main__":
    unittest.main()
