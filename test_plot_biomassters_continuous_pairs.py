import unittest
import numpy as np
from plot_biomassters_continuous_pairs import sample_pairs


class PairSamplingTest(unittest.TestCase):
    def test_pairs_are_reproducible_and_never_self_pairs(self):
        left, right = sample_pairs(100, 1000)
        other_left, other_right = sample_pairs(100, 1000)
        np.testing.assert_array_equal(left, other_left)
        np.testing.assert_array_equal(right, other_right)
        self.assertTrue(np.all(left != right))
        self.assertTrue(np.all((left >= 0) & (left < 100) & (right >= 0) & (right < 100)))
        with self.assertRaises(ValueError):
            sample_pairs(1, 10)


if __name__ == "__main__":
    unittest.main()
