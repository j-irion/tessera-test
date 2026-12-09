import unittest
import numpy as np
from plot_biomassters_median90_ecdf import ecdf_at


class EcdfTest(unittest.TestCase):
    def test_exact_pixel_cdf_with_ties(self):
        values = np.array([0., 0., 1., 3.])
        np.testing.assert_array_equal(ecdf_at(values, [0., .5, 1., 2., 3.]), [.5, .5, .75, .75, 1.])
        with self.assertRaises(ValueError):
            ecdf_at(np.array([]), [1.])


if __name__ == "__main__":
    unittest.main()
