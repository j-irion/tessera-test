import unittest
import numpy as np

from prepare_biomassters_median90 import select_records


class Median90Test(unittest.TestCase):
    def test_strict_threshold_and_original_order(self):
        records = [("a", 89.9), ("b", 90.0), ("c", 90.01), ("d", 140.)]
        self.assertEqual(select_records(records), [("c", 90.01), ("d", 140.)])

    def test_rejects_duplicate_and_nonfinite_records(self):
        with self.assertRaises(ValueError):
            select_records([("a", 91), ("a", 92)])
        with self.assertRaises(ValueError):
            select_records([("a", np.nan)])


if __name__ == "__main__":
    unittest.main()
