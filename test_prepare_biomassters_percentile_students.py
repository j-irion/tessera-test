import unittest

from prepare_biomassters_percentile_students import selected_ids


class PercentileStudentTest(unittest.TestCase):
    def test_strict_threshold_and_order(self):
        rows = [{"chip_id": "a", "p75_mg_ha": "145"}, {"chip_id": "b", "p75_mg_ha": "145.1"},
                {"chip_id": "c", "p75_mg_ha": "200"}]
        self.assertEqual(selected_ids(rows, 75, 145), ["b", "c"])

    def test_rejects_nonfinite_and_duplicates(self):
        with self.assertRaises(ValueError):
            selected_ids([{"chip_id": "a", "p95_mg_ha": "nan"}], 95, 268)
        with self.assertRaises(ValueError):
            selected_ids([{"chip_id": "a", "p95_mg_ha": "269"}] * 2, 95, 268)


if __name__ == "__main__":
    unittest.main()
