import unittest

from evaluate_biomassters_three_month_bins import validate_ready


class ThreeMonthBinsTest(unittest.TestCase):
    def test_requires_matching_splits_and_months(self):
        ready = {"splits": {"train": 653, "val": 1640, "test": 2773}, "training_months": [6, 7, 8],
                 "evaluation_month": 6, "training_observations": 1959}
        validate_ready(ready, 653)
        ready["evaluation_month"] = 7
        with self.assertRaises(ValueError): validate_ready(ready, 653)
        ready["evaluation_month"] = 6
        ready["training_observations"] = 653
        with self.assertRaises(ValueError): validate_ready(ready, 653)


if __name__ == "__main__":
    unittest.main()
