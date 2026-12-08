import unittest
import numpy as np

from plot_biomassters_regression_alternatives import neighbor_matrix, neighbors


class RegressionPlotsTest(unittest.TestCase):
    def test_self_excluded_even_for_identical_vectors(self):
        x = np.array([[1., 0.], [1., 0.], [0., 1.]])
        found = neighbors(x, 2)
        self.assertTrue(all(i not in row for i, row in enumerate(found)))
        self.assertEqual(found[0, 0], 1)
        with self.assertRaises(ValueError):
            neighbors(np.array([[0., 0.], [1., 0.]]), 1)

    def test_neighborhood_rows_are_normalized(self):
        labels = np.array([10., 20., 60.])
        indexes = np.array([[1, 2], [0, 2], [0, 1]])
        result, counts = neighbor_matrix(labels, indexes, np.array([0., 50., np.inf]))
        np.testing.assert_array_equal(counts, [2, 1])
        np.testing.assert_allclose(result, [[.5, .5], [1., 0.]])


if __name__ == "__main__":
    unittest.main()
