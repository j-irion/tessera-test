import math
import unittest

from extract_learning_curves import parse_student_history, parse_teacher_log

SAMPLE_TEACHER_LOG = """INFO - d - t - ============ Initialized logger ============
INFO - d - t - [val] ------- MSE and RMSE --------
                                      MSE \t 9400.0
                                      RMSE \t 97.237
INFO - d - t - ============ Starting epoch 0 ... ============
INFO - d - t - Epoch [0-5/4898]\tETA [x]\tTime [0.1|0.01]\tLoss 6295.3896 (8617.8086)\tlr 1.000e-05
                                      Training metrics: MSE 6295.390 (8700.1)
INFO - d - t - Epoch [0-4895/4898]\tETA [x]\tTime [0.1|0.01]\tLoss 5000.0000 (8100.0000)\tlr 1.000e-05
INFO - d - t - [val] ------- MSE and RMSE --------
                                      RMSE \t 91.500
INFO - d - t - ============ Starting epoch 1 ... ============
INFO - d - t - Epoch [1-4895/4898]\tETA [x]\tTime [0.1|0.01]\tLoss 4000.0000 (8100.0000)\tlr 1.000e-05
INFO - d - t - [val] ------- MSE and RMSE --------
                                      RMSE \t 85.000
INFO - d - t - Early stopping after 2 epochs; best validation epoch 1
INFO - d - t - [test] ------- MSE and RMSE --------
                                      RMSE \t 44.500
"""


class LearningCurveParserTest(unittest.TestCase):
    def test_teacher_log_excludes_test_and_aligns_epochs(self):
        parsed = parse_teacher_log(SAMPLE_TEACHER_LOG)
        self.assertEqual(parsed["val_rmse"], {0: 97.237, 1: 91.5, 2: 85.0})
        self.assertEqual(sorted(parsed["train_mse"]), [1, 2])
        self.assertAlmostEqual(parsed["train_mse"][2], 8100.0)
        self.assertEqual(parsed["max_epoch_boundary_offset_batches"], 3)

    def test_teacher_rejects_inconsistent_epoch_index(self):
        bad = SAMPLE_TEACHER_LOG.replace("Epoch [0-5/4898]", "Epoch [2-5/4898]")
        with self.assertRaises(ValueError):
            parse_teacher_log(bad)

    def test_student_history_and_best_epoch(self):
        h = [{"epoch": i, "train_mse": 400.0, "val_mse": 2500.0 if i != 3 else 1600.0,
              "val_rmse": 40.0 if i == 3 else 50.0, "lr": 1e-4} for i in range(1, 51)]
        m = {"best_epoch": 3, "best_val_mse": 1600.0}
        parsed = parse_student_history(h, m)
        self.assertAlmostEqual(math.sqrt(parsed["train_mse"][1]), 20.0)
        self.assertEqual(parsed["val_rmse"][3], 40.0)
        m_bad = {"best_epoch": 4, "best_val_mse": 1600.0}
        with self.assertRaises(ValueError):
            parse_student_history(h, m_bad)


if __name__ == "__main__": unittest.main()
