import unittest

from prepare_biomassters_median90_student import validate_subset


class Median90StudentTest(unittest.TestCase):
    def setUp(self):
        self.ids = [f"{i:08x}" for i in range(668)]
        self.splits = {"train": self.ids, "val": ["val"], "test": ["test"]}
        self.manifest = {"selection": {"threshold_mg_ha": 90, "comparison": "strictly_greater_than"},
                         "training_chip_ids": self.ids.copy(), "training_median_mg_ha": [91.] * 668}

    def test_exact_training_subset(self):
        self.assertEqual(validate_subset(self.manifest, self.splits), self.ids)

    def test_rejects_bad_threshold_and_leakage(self):
        self.manifest["training_median_mg_ha"][0] = 90.
        with self.assertRaises(ValueError):
            validate_subset(self.manifest, self.splits)
        self.manifest["training_median_mg_ha"][0] = 91.
        self.splits["test"].append(self.ids[0])
        with self.assertRaises(ValueError):
            validate_subset(self.manifest, self.splits)

    def test_rejects_duplicate_ids(self):
        self.manifest["training_chip_ids"][0] = self.ids[1]
        with self.assertRaises(ValueError):
            validate_subset(self.manifest, self.splits)


if __name__ == "__main__":
    unittest.main()
