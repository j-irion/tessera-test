import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate_biomassters_terramind_folds import summarize
from prepare_biomassters_terramind_folds import FOLDS, load_folds, statistics


class TerraMindFoldsTest(unittest.TestCase):
    def test_partition_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp); plan = {"seed": 234, "random10_partition": list(FOLDS), "subsets": {}}
            training = [f"chip{i:02}" for i in range(20)]
            for i, name in enumerate(FOLDS):
                raw = json.dumps({"seed": 234, "chip_ids": training[2*i:2*i+2]}).encode()
                (path / f"{name}.json").write_bytes(raw)
                plan["subsets"][name] = {"count": 2, "manifest_sha256": hashlib.sha256(raw).hexdigest()}
            (path / "replication_plan.json").write_text(json.dumps(plan))
            folds = load_folds(training, ["val"], ["test"], path)
            self.assertEqual(folds[FOLDS[-1]], training[-2:])
            with self.assertRaises(ValueError): load_folds(training, [training[0]], ["test"], path)
            (path / f"{FOLDS[-1]}.json").write_text("{}")
            with self.assertRaises(ValueError): load_folds(training, ["val"], ["test"], path)

    def test_statistics_and_ten_fold_summary(self):
        result = statistics(np.array([4.]), np.array([10.]), 2)
        self.assertEqual(result["mean"], [2.]); self.assertEqual(result["std"], [1.])
        with self.assertRaises(ValueError): statistics(np.array([1.]), np.array([1.]), 0)
        items = [{"raw_five_bin_statistics": {"overall_rmse": float(i)}, "bin_rmse": [float(i)]*4} for i in range(10)]
        summary = summarize(items)
        self.assertEqual(summary["n"], 10); self.assertEqual(summary["overall_mean"], 4.5)
        self.assertEqual(summary["bin_mean"], [4.5]*4)
        with self.assertRaises(ValueError): summarize(items[:-1])


if __name__ == "__main__": unittest.main()
