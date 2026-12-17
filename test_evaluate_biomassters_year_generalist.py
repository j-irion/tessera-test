import unittest

from evaluate_biomassters_year_generalist import validate_entry


class YearGeneralistTest(unittest.TestCase):
    def test_validates_season_and_teacher_provenance(self):
        seasonal = {"seed": 234, "season": "winter", "teacher": None,
                    "training_months": [3, 4, 5], "test_chips": 2773}
        validate_entry(seasonal, "supervised", "winter")
        with self.assertRaises(ValueError): validate_entry(seasonal, "terramind", "winter")
        with self.assertRaises(ValueError): validate_entry(seasonal, "supervised", "spring")
        annual = {"seed": 234, "season": "year", "teacher": "terramind",
                  "training_months": list(range(12)), "test_chips": 2773}
        validate_entry(annual, "terramind", "year")
        annual["test_chips"] = 2772
        with self.assertRaises(ValueError): validate_entry(annual, "terramind", "year")


if __name__ == "__main__":
    unittest.main()
