import unittest

from biomassters_kd import subsets
from prepare_biomassters_kd_folds import make_partitions


class FoldTest(unittest.TestCase):
    def test_partitions_reuse_existing_subsets_and_cover_training_once(self):
        chips = [f"{i:08x}" for i in range(6531)]
        initial = subsets(chips)
        ten, fifty = make_partitions(chips, initial["random10"], initial["random50"])
        self.assertEqual(ten[0], initial["random10"])
        self.assertEqual(fifty[0], initial["random50"])
        self.assertEqual(sorted(map(len, fifty)), [3265, 3266])
        self.assertEqual(sorted(map(len, ten)), [653]*9 + [654])
        for folds in (ten, fifty):
            flat = [chip for fold in folds for chip in fold]
            self.assertEqual(len(flat), len(set(flat)))
            self.assertEqual(set(flat), set(chips))
        self.assertEqual((ten, fifty), make_partitions(chips, initial["random10"], initial["random50"]))
        with self.assertRaises(ValueError):
            make_partitions(chips, initial["random10"][::-1], initial["random50"])


if __name__ == "__main__":
    unittest.main()
