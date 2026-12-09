import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from prepare_biomassters_median90 import random_training_chips, select_records


class Median90Test(unittest.TestCase):
    def test_strict_threshold_and_original_order(self):
        records = [("a", 89.9), ("b", 90.0), ("c", 90.01), ("d", 140.)]
        self.assertEqual(select_records(records), [("c", 90.01), ("d", 140.)])

    def test_saved_random_subset_requires_matching_hash_and_training_membership(self):
        training = [f"{i:08x}" for i in range(700)]
        with tempfile.TemporaryDirectory() as d:
            manifest, plan = Path(d) / "random10.json", Path(d) / "plan.json"
            manifest.write_text(json.dumps({"seed": 234, "chip_ids": training[:653]}))
            plan.write_text(json.dumps({"subsets": {"random10": {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}}}))
            self.assertEqual(random_training_chips(manifest, plan, training), training[:653])
            with self.assertRaises(ValueError):
                random_training_chips(manifest, plan, training[:652])
            manifest.write_text(manifest.read_text() + " ")
            with self.assertRaises(ValueError):
                random_training_chips(manifest, plan, training)

    def test_rejects_duplicate_and_nonfinite_records(self):
        with self.assertRaises(ValueError):
            select_records([("a", 91), ("a", 92)])
        with self.assertRaises(ValueError):
            select_records([("a", np.nan)])


if __name__ == "__main__":
    unittest.main()
