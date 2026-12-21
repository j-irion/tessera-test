import unittest

from evaluate_biomassters_year_matched import validate_metrics


class YearMatchedEvaluationTest(unittest.TestCase):
    def test_requires_matching_budget_spring_evaluation_and_cache_mode(self):
        info = {"method": "supervised_mse", "teacher": None, "budget": "matched_year", "season": "year", "seed": 234,
                "train_chips": 6951, "train_observations": 20433, "epochs": 50, "batch_size": 8,
                "training_months": list(range(12)), "validation_season": "spring", "test_season": "spring",
                "validation_chips": 1403, "validation_observations": 4209, "test_chips": 2773,
                "test_observations": 8319, "sampled_observations_sha256": "expected"}
        validate_metrics(info, "supervised", "expected")
        with self.assertRaises(ValueError): validate_metrics(info, "terramind", "expected")
        with self.assertRaises(ValueError): validate_metrics(info, "supervised", "wrong")
        info["validation_season"] = "winter"
        with self.assertRaises(ValueError): validate_metrics(info, "supervised", "expected")


if __name__ == "__main__":
    unittest.main()
