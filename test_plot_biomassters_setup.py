import unittest

from plot_biomassters_setup import monthly_counts


class SetupCountsTest(unittest.TestCase):
    def test_counts_only_matching_s2_and_marks_high_cloud(self):
        ids = {"train": {"aaaaaaaa"}, "test": {"bbbbbbbb"}}
        rows = [
            {"chip_id": "aaaaaaaa", "satellite": "S2", "filename": "aaaaaaaa_S2_06.tif", "cloud_percentage": "95"},
            {"chip_id": "aaaaaaaa", "satellite": "S2", "filename": "aaaaaaaa_S2_07.tif", "cloud_percentage": "94.9"},
            {"chip_id": "bbbbbbbb", "satellite": "S2", "filename": "bbbbbbbb_S2_06.tif", "cloud_percentage": "0"},
            {"chip_id": "aaaaaaaa", "satellite": "S1"},
            {"chip_id": "cccccccc", "satellite": "S2"},
        ]
        counts, cloudy, observed = monthly_counts(rows, ids)
        self.assertEqual((counts["train"][6], counts["train"][7], counts["test"][6]), (1, 1, 1))
        self.assertEqual((cloudy["train"][6], cloudy["train"][7]), (1, 0))
        self.assertEqual(len(observed["train"]), 2)
        with self.assertRaises(ValueError):
            monthly_counts(rows + rows[:1], ids)


if __name__ == "__main__":
    unittest.main()
