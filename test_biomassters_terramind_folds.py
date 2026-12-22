import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate_biomassters_terramind_folds as evaluator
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

    def test_other_teacher_summary_reuses_correct_first_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); baselines = {}
            for mode in evaluator.MODES:
                baseline = root / f"{mode}.json"; baselines[mode] = baseline
                item = {"counts": [1, 2, 3, 4], "bin_rmse": [1., 2., 3., 4.],
                        "raw_five_bin_statistics": {"overall_rmse": 5.}}
                baseline.write_text(json.dumps({"ssl4eo_random10": item}))
                out = root / "other/evaluation/ssl4eo" / mode; out.mkdir(parents=True)
                for fold in FOLDS[1:]: (out / f"{fold}.json").write_text(json.dumps(item))
            with patch.object(evaluator, "OTHER_RUN", root / "other"), patch.object(evaluator, "BASELINES", baselines):
                evaluator.summarize_all("ssl4eo")
                result = json.loads((root / "other/evaluation/ssl4eo/results.json").read_text())
                self.assertEqual(result["summary"]["one_month"]["n"], 10)
                self.assertEqual(result["summary"]["three_month"]["overall_mean"], 5.)
                with self.assertRaises(FileExistsError): evaluator.summarize_all("ssl4eo")


if __name__ == "__main__": unittest.main()
