import numpy as np
import unittest

import analyze_biomassters_spatial_clusters as ana


class SpatialClusterTests(unittest.TestCase):
    def test_connected_components_and_threshold_splitting(self):
        # Two adjacent 2x2 patches: values 25 and 75. Each is separate at width 50 but one patch at 0-100.
        arr = np.full((6, 6), 500.0, dtype=np.float32)
        arr[:2, :2] = 25
        arr[2:4, 2:4] = 75
        _, rows = ana.analyze_array(arr)
        by_id = {r["bin_id"]: r for r in rows}
        self.assertEqual(by_id["b0_50"]["components"], 1)
        self.assertEqual(by_id["b50_100"]["components"], 1)
        # Diagonal corner contact merges into one component under 8-connectivity.
        self.assertEqual(by_id["b0_100"]["components"], 1)
        self.assertEqual(by_id["b0_100"]["largest_pixels"], 8)
        arr2 = np.full((6, 8), 500.0, dtype=np.float32)
        arr2[:2, :2] = 25; arr2[2:4, 5:7] = 75
        _, rows2 = ana.analyze_array(arr2)
        by_id2 = {r["bin_id"]: r for r in rows2}
        self.assertEqual(by_id2["b0_100"]["components"], 2)

    def test_moran_and_local_sd_behave_for_clustered_vs_checkerboard(self):
        clustered = np.zeros((16, 16), dtype=np.float32)
        clustered[:8] = 100
        checker = np.indices((16, 16)).sum(axis=0) % 2 * 100.0
        self.assertGreater(ana.morans_i(clustered), 0.8)
        self.assertLess(ana.morans_i(checker), -0.5)
        sd = ana.local_sd_map(clustered, 3)
        self.assertEqual(sd[4, 4], 0.0)
        self.assertAlmostEqual(sd[7, 4], 100 * (2 ** 0.5) / 3, places=5)

    def test_exact_zero_and_positive_split_and_reject_bad(self):
        arr = np.array([[0.0, 10.0], [60.0, 150.0]], dtype=np.float32)
        _, rows = ana.analyze_array(arr)
        by_id = {r["bin_id"]: r for r in rows}
        self.assertEqual(by_id["exact0"]["pixels"], 1)
        self.assertEqual(by_id["pos0_50"]["pixels"], 1)
        self.assertEqual(by_id["b0_50"]["pixels"], 2)
        with self.assertRaises(ValueError):
            ana.analyze_array(np.array([[np.nan]], dtype=np.float32))


class EndToEndSyntheticTest(unittest.TestCase):
    def test_full_pipeline_on_synthetic_project(self):
        import json, sys, tempfile
        from pathlib import Path
        from unittest.mock import patch
        import rasterio, tifffile
        from rasterio.transform import from_origin
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            for sub in ("biomassters_paper_01/train_agbm", "biomassters_paper_01/test_agbm",
                        "biomassters_paper_01/train_features", "biomassters_paper_01/test_features",
                        "biomassters_year_seasons_01/teacher"):
                (data / sub).mkdir(parents=True, exist_ok=True)
            def write_tif(path, arr):
                with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                                   count=1 if arr.ndim == 2 else arr.shape[0], dtype="float32", transform=from_origin(0, 0, 10, 10)) as dst:
                    if arr.ndim == 2: dst.write(arr, 1)
                    else: dst.write(arr)
            for split, n in (("train", 4), ("test", 4)):
                ids = [f"{split}{i}" for i in range(n)]
                (data / "biomassters_paper_01" / f"{split}_Data_list.csv").write_text("chip_id\n" + "\n".join(ids) + "\n")
                if split == "train":
                    (data / "biomassters_year_seasons_01/teacher/train_Data_list.csv").write_text("chip_id\n" + "\n".join(ids) + "\n")
                for i, cid in enumerate(ids):
                    yy, xx = np.indices((256, 256))
                    arr = np.where(xx < 60 + i * 25, (i * 7) % 90, 40 + (yy % 7) * 35).astype(np.float32)
                    write_tif(data / f"biomassters_paper_01/{split}_agbm/{cid}_agbm.tif", arr)
                    feat = np.stack([np.full((256, 256), b * 100, dtype=np.float32) for b in range(1, 12)], axis=-1)
                    tifffile.imwrite(data / f"biomassters_paper_01/{split}_features/{cid}_S2_06.tif", feat)
            (data / "biomassters_dataset_structure_02").mkdir()
            (data / "biomassters_dataset_structure_02/metadata.json").write_text(json.dumps({"example_chips": ["train0", "train1", "train2", "train3"]}))
            out = root / "results/out"
            argv = ["analyze_biomassters_spatial_clusters.py", "--project", str(root), "--output", str(out), "--workers", "1", "--null-chips", "2", "--permutations", "1"]
            with patch.object(sys, "argv", argv):
                ana.main()
            self.assertTrue((out / "01_referenced_four_chips_spatial_structure.png").is_file())
            self.assertTrue((out / "03_cluster_moran_variance_summary.pdf").is_file())
            self.assertTrue((out / "05_value_distribution_and_local_sd_scales.png").is_file())
            self.assertTrue((out / "metadata.json").is_file())


if __name__ == "__main__":
    unittest.main()
