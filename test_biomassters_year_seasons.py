import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from biomassters_year_seasons import AnnualBioMassters, SEASONS
from prepare_biomassters_year_seasons import common_season_ids, observation_hash


class YearSeasonTest(unittest.TestCase):
    def test_available_months_are_individual_examples_and_missing_never_zero_filled(self):
        with tempfile.TemporaryDirectory() as d:
            def fake_init(obj, *args, **kwargs):
                obj.id_list = pd.Series(["000000aa", "000000bb"]); obj.dir_features = Path(d)
                obj.multi_temporal = 1; obj.split = "train"
            for chip, months in (("000000aa", (0, 3, 6)), ("000000bb", (6, 8))):
                for m in months: (Path(d) / f"{chip}_S2_{m:02d}.tif").touch()
            with patch("pangaea.datasets.biomassters.BioMassters.__init__", fake_init), \
                 patch("pangaea.datasets.biomassters.BioMassters.__getitem__", lambda obj, i: (obj.id_list.iloc[i], obj.temp)):
                year = AnnualBioMassters(); self.assertEqual(len(year), 5)
                self.assertEqual([year[i] for i in range(len(year))], [("000000aa", 0), ("000000aa", 3), ("000000aa", 6), ("000000bb", 6), ("000000bb", 8)])
                spring = AnnualBioMassters(months=SEASONS["spring"]); self.assertEqual([spring[i] for i in range(len(spring))], [("000000aa", 6), ("000000bb", 6), ("000000bb", 8)])
                with self.assertRaises(IndexError): spring[len(spring)]
                (Path(d) / "000000aa_S2_06.tif").unlink()
                with self.assertRaises(FileNotFoundError): spring[0]

    def test_common_chips_and_observation_hash(self):
        months = {"a": {0, 3, 6, 9}, "b": {3, 6, 9}, "c": {1, 4, 7, 10}}
        self.assertEqual(common_season_ids(["a", "b", "c"], months), ["a", "c"])
        self.assertNotEqual(observation_hash(["a", "c"], months), observation_hash(["c", "a"], months))
        self.assertNotEqual(observation_hash(["a"], months), observation_hash(["a"], {"a": {0, 3, 6, 10}}))


if __name__ == "__main__":
    unittest.main()
