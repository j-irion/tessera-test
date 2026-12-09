import math
import unittest
from summarize_biomassters_bins import four_bins


class FourBinsTest(unittest.TestCase):
    def test_merges_squared_errors_not_rmse(self):
        counts, rmse = four_bins([2, 2, 2, 1, 9], [8, 18, 32, 100, 3600])
        self.assertEqual(counts, [2, 2, 2, 10])
        self.assertEqual(rmse[:3], [2, 3, 4])
        self.assertAlmostEqual(rmse[3], math.sqrt(370))
        with self.assertRaises(ValueError):
            four_bins([1], [1])
        with self.assertRaises(ValueError):
            four_bins([1]*5, [1, 1, -1, 1, 1])


if __name__ == "__main__":
    unittest.main()
