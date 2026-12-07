import unittest
from prepare_biomassters_timeseries_data import select_sequences


class SequenceSelectionTest(unittest.TestCase):
    def test_selects_all_optical_months_and_preserves_splits(self):
        rows = [
            {"chip_id": "0000000a", "split": "train", "satellite": "S2", "filename": "0000000a_S2_00.tif"},
            {"chip_id": "0000000a", "split": "train", "satellite": "S2", "filename": "0000000a_S2_11.tif"},
            {"chip_id": "0000000a", "split": "train", "satellite": "S1", "filename": "0000000a_S1_01.tif"},
            {"chip_id": "0000000b", "split": "validate", "satellite": "S2", "filename": "0000000b_S2_02.tif"},
            {"chip_id": "0000000c", "split": "test", "satellite": "S2", "filename": "0000000c_S2_03.tif"},
        ]
        result = select_sequences(rows)
        self.assertEqual(result["train"]["0000000a"], ["0000000a_S2_00.tif", "0000000a_S2_11.tif"])
        self.assertEqual(list(result["val"]), ["0000000b"])
        rows.append(rows[0])
        with self.assertRaises(ValueError):
            select_sequences(rows)


if __name__ == "__main__":
    unittest.main()
