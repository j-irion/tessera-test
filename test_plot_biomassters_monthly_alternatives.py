import unittest
import numpy as np

from plot_biomassters_monthly_alternatives import summarize


class MonthlyAlternativesTest(unittest.TestCase):
    def test_pooled_rmse_and_monthly_completeness(self):
        chips = ["a", "b"]
        rows = [{"chip_id": chip, "month": m, "counts": [16384]*4,
                 "squared_errors": [16384*float((m+1)**2)]*4} for chip in chips for m in range(12)]
        per_chip, overall, bins, annual = summarize(rows, chips)
        np.testing.assert_allclose(overall, np.arange(1, 13))
        np.testing.assert_allclose(per_chip[0], overall)
        np.testing.assert_allclose(bins[0], [1]*4)
        np.testing.assert_allclose(annual, np.sqrt(np.mean(np.arange(1, 13)**2)))
        with self.assertRaises(ValueError): summarize(rows[:-1], chips)
        with self.assertRaises(ValueError): summarize(rows + rows[:1], chips)


if __name__ == "__main__": unittest.main()
