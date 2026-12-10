import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from biomassters_three_month import ThreeMonthBioMassters
from prepare_biomassters_three_month import validate_subsets


class ThreeMonthTest(unittest.TestCase):
    def test_training_visits_each_month_and_evaluation_uses_march(self):
        with tempfile.TemporaryDirectory() as d:
            ds = ThreeMonthBioMassters.__new__(ThreeMonthBioMassters)
            ds.id_list = pd.Series(["000000aa", "000000bb"])
            ds.dir_features = Path(d)
            for chip in ds.id_list:
                for month in (6, 7, 8): (ds.dir_features / f"{chip}_S2_{month:02d}.tif").touch()
            with patch("pangaea.datasets.biomassters.BioMassters.__getitem__", lambda obj, i: (obj.id_list.iloc[i], obj.temp)):
                ds.split = "train"
                self.assertEqual(len(ds), 6)
                self.assertEqual([ds[i] for i in range(6)], [(chip, m) for chip in ds.id_list for m in (6, 7, 8)])
                ds.split = "val"
                self.assertEqual(len(ds), 2)
                self.assertEqual([ds[i] for i in range(2)], [(chip, 6) for chip in ds.id_list])
                with self.assertRaises(IndexError): ds[2]
                (ds.dir_features / "000000aa_S2_06.tif").unlink()
                with self.assertRaises(FileNotFoundError): ds[0]

    def test_subsets_are_training_chips_without_leakage(self):
        full = [f"{i:08x}" for i in range(6531)]
        groups = {"full": full, "random10": full[:653], "median90": full[100:768]}
        val, test = [f"v{i}" for i in range(1640)], [f"t{i}" for i in range(2773)]
        validate_subsets(groups, val, test)
        groups["median90"][0] = val[0]
        with self.assertRaises(ValueError): validate_subsets(groups, val, test)


if __name__ == "__main__":
    unittest.main()
