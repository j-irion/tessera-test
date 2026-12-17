import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from biomassters_kd import Student, View, expand_three_month_indices, hash_annual_observations, read_manifest, seasonal_observation_indices, subsets


class KdTest(unittest.TestCase):
    def test_uniform_subsets_are_disjoint_reproducible_and_exact(self):
        chips = [f"{i:08x}" for i in range(6531)]
        a, b = subsets(chips), subsets(chips)
        self.assertEqual(a, b)
        self.assertEqual((len(a["random10"]), len(a["random50"])), (653, 3265))
        self.assertFalse(set(a["random10"]) & set(a["random50"]))
        self.assertTrue(set(a["random10"]) | set(a["random50"]) <= set(chips))
        with self.assertRaises(ValueError):
            subsets(["same"] * 10)

    def test_cached_targets_follow_original_chip_index(self):
        class Fake:
            def __getitem__(self, i):
                return {"image": {"optical": torch.ones(10, 1, 2, 2)}, "target": torch.full((2, 2), i)}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cache.npy"
            np.save(path, np.stack([np.full((2, 2), i, np.float32) for i in range(5)]))
            view = View(Fake(), lambda x: x, [3, 1], path)
            self.assertEqual(view[0][2], 3)
            self.assertTrue(torch.all(view[0][1] == 3))
            self.assertTrue(torch.all(view[1][1] == 1))

    def test_three_month_cache_indices_follow_chip_order(self):
        indices = expand_three_month_indices([3, 1])
        self.assertEqual(indices, [9, 10, 11, 3, 4, 5])
        class Fake:
            def __getitem__(self, i):
                return {"image": {"optical": torch.ones(10, 1, 2, 2)}, "target": torch.full((2, 2), -1)}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cache.npy"
            np.save(path, np.stack([np.full((2, 2), i, np.float32) for i in range(12)]))
            view = View(Fake(), lambda x: x, indices, path)
            for i, index in enumerate(indices):
                self.assertEqual(view[i][2], index)
                self.assertTrue(torch.all(view[i][1] == index))

    def test_season_indices_and_annual_hash_follow_actual_observations(self):
        import pandas as pd
        class Fake:
            id_list = pd.Series(["a", "b", "c"])
            observations = [(0, 3), (0, 6), (0, 8), (1, 4), (2, 6), (2, 9)]
        dataset = Fake()
        self.assertEqual(seasonal_observation_indices(dataset.observations, [0, 2], (6, 7, 8)), [1, 2, 4])
        self.assertEqual(seasonal_observation_indices(dataset.observations, [0, 1, 2], range(12)), list(range(6)))
        self.assertEqual(seasonal_observation_indices(dataset.observations, [1], range(12)), [3])
        expected = hashlib.sha256(b"a:03\na:06\na:08\nb:04\nc:06\nc:09").hexdigest()
        self.assertEqual(hash_annual_observations(dataset), expected)

    def test_manifest_checksum_detects_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "random10.json"
            manifest.write_text(json.dumps({"chip_ids": ["a", "b"]}))
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            (root / "replication_plan.json").write_text(json.dumps({"subsets": {"random10": {"manifest_sha256": digest}}}))
            self.assertEqual(read_manifest(root, "random10"), ["a", "b"])
            manifest.write_text(json.dumps({"chip_ids": ["a", "c"]}))
            with self.assertRaises(ValueError):
                read_manifest(root, "random10")

    def test_student_dense_forward_backward(self):
        torch.set_num_threads(1)
        model = Student(10).eval()
        x = torch.randn(2, 10, 224, 224)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 256, 256))
        loss = y.square().mean(); loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))


if __name__ == "__main__":
    unittest.main()
