import unittest
import numpy as np
import torch

from extract_biomassters_area_features import area_means
from plot_biomassters_area_features import cross_chip_neighbors, random_cross_chip


class AreaFeatureTest(unittest.TestCase):
    def test_area_aggregation_preserves_constant(self):
        x = area_means(torch.full((2, 1, 256, 256), 7.0))
        self.assertEqual(tuple(x.shape), (2, 1, 14, 14))
        torch.testing.assert_close(x, torch.full_like(x, 7.0))
        with self.assertRaises(ValueError):
            area_means(torch.ones(1, 1, 200, 200))

    def test_neighbors_exclude_same_chip_and_rank_by_cosine(self):
        x = np.array([[1., 0.], [.99, .01], [.8, .2], [0., 1.]])
        chips = np.array([0, 0, 1, 2])
        near = cross_chip_neighbors(x, chips, 2)
        self.assertEqual(near[0, 0], 2)
        self.assertTrue(np.all(chips[near] != chips[:, None]))
        random = random_cross_chip(chips, 30, 234)
        self.assertTrue(np.all(chips[random] != chips[:, None]))
        np.testing.assert_array_equal(random, random_cross_chip(chips, 30, 234))
        with self.assertRaises(ValueError):
            cross_chip_neighbors(x, np.zeros(4), 1)


if __name__ == "__main__":
    unittest.main()
