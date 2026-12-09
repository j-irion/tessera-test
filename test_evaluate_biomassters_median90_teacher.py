import unittest
from evaluate_biomassters_median90_teacher import compare_bins


class Median90TeacherBinsTest(unittest.TestCase):
    def test_difference_sign_and_shape(self):
        self.assertEqual(compare_bins([2., 4., 6., 8.], [3., 2., 6., 7.]), [1., -2., 0., -1.])
        with self.assertRaises(ValueError):
            compare_bins([1.], [1.])


if __name__ == "__main__":
    unittest.main()
