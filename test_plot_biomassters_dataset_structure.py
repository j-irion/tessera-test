import unittest
import numpy as np

from plot_biomassters_dataset_structure import ecdf_curve, semivariances


class DatasetStructureTest(unittest.TestCase):
    def test_semivariance_constant_and_linear_maps(self):
        rng = np.random.default_rng(42)
        np.testing.assert_array_equal(semivariances(np.ones((8, 8)), [1, 2], rng), [0, 0])
        image = np.tile(np.arange(8), (8, 1))
        np.testing.assert_allclose(semivariances(image, [1, 2], rng), [.25, 1.0])
        with self.assertRaises(ValueError):
            semivariances(image, [8], rng)

    def test_empirical_cdf_is_ordered_and_ends_at_one(self):
        x, y = ecdf_curve([3., 1., 2.])
        np.testing.assert_array_equal(x, [1., 2., 3.])
        np.testing.assert_allclose(y, [1/3, 2/3, 1])
        with self.assertRaises(ValueError):
            ecdf_curve([])


if __name__ == "__main__":
    unittest.main()
