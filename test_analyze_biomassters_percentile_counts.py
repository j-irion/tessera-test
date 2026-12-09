import unittest
import numpy as np
from analyze_biomassters_percentile_counts import pixel_percentiles, threshold_counts


class PercentileCountsTest(unittest.TestCase):
    def test_linear_percentiles_and_strict_thresholds(self):
        values = pixel_percentiles(np.array([[0, 100], [200, 300]], dtype=np.float32))
        np.testing.assert_allclose(values, [150, 225, 285])
        self.assertEqual(threshold_counts(values, [150, 225, 300]), [2, 1, 0])

    def test_invalid_values_rejected(self):
        for value in (np.array([[np.nan]]), np.array([[-1]]), np.zeros(2)):
            with self.assertRaises(ValueError):
                pixel_percentiles(value)
        with self.assertRaises(ValueError):
            threshold_counts([1., float("nan")], [2])


if __name__ == "__main__":
    unittest.main()
