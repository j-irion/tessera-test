import unittest
import numpy as np

from plot_biomassters_regression_alternatives import neighbors


class RegressionPlotsTest(unittest.TestCase):
    def test_self_excluded_even_for_identical_vectors(self):
        x = np.array([[1., 0.], [1., 0.], [0., 1.]])
        found = neighbors(x, 2)
        self.assertTrue(all(i not in row for i, row in enumerate(found)))
        self.assertEqual(found[0, 0], 1)
        with self.assertRaises(ValueError):
            neighbors(np.array([[0., 0.], [1., 0.]]), 1)


if __name__ == "__main__":
    unittest.main()
