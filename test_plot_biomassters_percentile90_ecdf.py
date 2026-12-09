import unittest
from plot_biomassters_percentile90_ecdf import selected_ids


class PercentileEcdfTest(unittest.TestCase):
    def test_matched_rules_can_select_different_chips(self):
        rows = [{"chip_id": "a", "p75_mg_ha": "146", "p95_mg_ha": "260"},
                {"chip_id": "b", "p75_mg_ha": "144", "p95_mg_ha": "269"}]
        self.assertEqual(selected_ids(rows, 75, 145), ["a"])
        self.assertEqual(selected_ids(rows, 95, 268), ["b"])

    def test_strict_threshold_and_duplicate_validation(self):
        rows = [{"chip_id": "a", "p75_mg_ha": "90"}, {"chip_id": "b", "p75_mg_ha": "90.01"}]
        self.assertEqual(selected_ids(rows, 75), ["b"])
        with self.assertRaises(ValueError):
            selected_ids([rows[1], rows[1]], 75)
        with self.assertRaises(ValueError):
            selected_ids([{"chip_id": "x", "p75_mg_ha": "nan"}], 75)


if __name__ == "__main__":
    unittest.main()
