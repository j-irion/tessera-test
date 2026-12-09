import unittest
import numpy as np
from analyze_biomassters_median_subsets import summarize_map


class MedianSubsetTest(unittest.TestCase):
    def test_exact_boundaries_and_strict_threshold(self):
        median, counts = summarize_map(np.array([[0, 100], [200, 300]], dtype=np.float32))
        self.assertEqual(median, 150)
        self.assertFalse(median > 150)
        self.assertEqual(counts, [1, 1, 1, 1])
        median, counts = summarize_map(np.array([[200, 201], [300, 400]], dtype=np.float32))
        self.assertEqual(median, 250.5)
        self.assertTrue(median > 200)
        self.assertEqual(counts, [0, 0, 2, 2])

    def test_invalid_reference_is_rejected(self):
        for invalid in [np.array([[np.nan]]), np.array([[-1]]), np.zeros(2)]:
            with self.assertRaises(ValueError):
                summarize_map(invalid)


if __name__ == "__main__":
    unittest.main()
