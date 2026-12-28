import math
import unittest
from unittest.mock import MagicMock, Mock, patch

import evaluate_biomassters_year_seasons as annual
from evaluate_biomassters_year_seasons import summarize_errors


class YearEvaluationTest(unittest.TestCase):
    def test_teacher_preprocessing_uses_encoder_size_and_batch(self):
        model = Mock(); model.cuda.return_value.eval.return_value = model
        dataset = MagicMock(); dataset.id_list = ["chip"]; dataset.__len__.return_value = 1
        with patch.object(annual, "preprocessor", return_value="prep") as prep, \
             patch.object(annual, "View", return_value="view"), \
             patch.object(annual, "loader", side_effect=RuntimeError("stop after setup")) as make_loader, \
             patch.object(annual.torch, "zeros", return_value=Mock()):
            with self.assertRaisesRegex(RuntimeError, "stop after setup"):
                annual.evaluate(model, dataset, "cfg", ["B4", "B3", "B2"], True, "convnext", input_size=256, batch_size=1)
            prep.assert_called_once_with("cfg", ["B4", "B3", "B2"], 256)
            make_loader.assert_called_once_with("view", 1)

    def test_pixel_and_chip_metrics(self):
        counts = [10000, 20000, 30000, 30000, 41072]
        errors = [5 * n for n in counts]
        result = summarize_errors(counts, errors, [65536, 9 * 65536], [1, 1])
        self.assertAlmostEqual(result["pooled_pixel_rmse"], math.sqrt(5))
        self.assertAlmostEqual(result["equal_chip_rmse"], math.sqrt(5))
        self.assertAlmostEqual(result["mean_chip_rmse"], 2.)
        self.assertEqual(result["counts"], [10000, 20000, 30000, 71072])

    def test_equal_chip_weight_does_not_overweight_more_months(self):
        counts = [10000, 30000, 50000, 50000, 56608]
        errors = [n * (19 / 3) for n in counts]
        result = summarize_errors(counts, errors, [65536, 18 * 65536], [1, 2])
        self.assertAlmostEqual(result["pooled_pixel_rmse"], math.sqrt(19 / 3))
        self.assertAlmostEqual(result["equal_chip_rmse"], math.sqrt(5))
        self.assertAlmostEqual(result["mean_chip_rmse"], 2.)

    def test_rejects_missing_chip_or_inconsistent_error(self):
        with self.assertRaises(ValueError): summarize_errors([1] * 5, [1] * 5, [1], [0])
        with self.assertRaises(ValueError): summarize_errors([10000, 20000, 30000, 30000, 41072], [1] * 5, [1, 1], [1, 1])


if __name__ == "__main__":
    unittest.main()
