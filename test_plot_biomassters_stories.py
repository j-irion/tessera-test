import unittest
import numpy as np
from plot_biomassters_stories import kcenter


class StoryTest(unittest.TestCase):
    def test_farthest_first_is_deterministic_and_selects_unique_chips(self):
        x = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        result = kcenter(x, 3, 0)
        np.testing.assert_array_equal(result[:2], [0, 2])
        self.assertEqual(len(set(result)), 3)
        np.testing.assert_array_equal(result, kcenter(x, 3, 0))
        with self.assertRaises(ValueError):
            kcenter(np.zeros((2, 2)), 1, 0)
        with self.assertRaises(ValueError):
            kcenter(x, 5, 0)


if __name__ == "__main__":
    unittest.main()
