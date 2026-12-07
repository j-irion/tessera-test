import unittest
from prepare_biomassters_data import select_chips


class BioMasstersSplitsTest(unittest.TestCase):
    def test_selects_s2_month_six_and_keeps_official_splits(self):
        rows = [
            {"chip_id": "a", "split": "train", "satellite": "S2", "filename": "a_S2_06.tif"},
            {"chip_id": "a", "split": "train", "satellite": "S1", "filename": "a_S1_06.tif"},
            {"chip_id": "b", "split": "validate", "satellite": "S2", "filename": "b_S2_06.tif"},
            {"chip_id": "c", "split": "test", "satellite": "S2", "filename": "c_S2_06.tif"},
            {"chip_id": "d", "split": "train", "satellite": "S2", "filename": "d_S2_05.tif"},
        ]
        self.assertEqual(select_chips(rows), {"train": ["a"], "val": ["b"], "test": ["c"]})
        rows.append({"chip_id": "a", "split": "test", "satellite": "S1", "filename": "a_S1_01.tif"})
        with self.assertRaises(ValueError):
            select_chips(rows)


if __name__ == "__main__":
    unittest.main()
