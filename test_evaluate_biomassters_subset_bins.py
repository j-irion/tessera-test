import unittest

from evaluate_biomassters_subset_bins import read_test_rmse


class SubsetBinTest(unittest.TestCase):
    def test_reads_completed_teacher_metric(self):
        log = "[val] RMSE 99\n[test] ------- MSE and RMSE --------\n MSE 25\n RMSE 5.000\n"
        self.assertEqual(read_test_rmse(log), 5.)
        with self.assertRaises(ValueError):
            read_test_rmse("[val] RMSE 5.000")


if __name__ == "__main__":
    unittest.main()
