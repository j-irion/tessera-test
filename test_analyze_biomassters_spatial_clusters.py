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

    def test_component_size_threshold_boundaries(self):
        mask = np.zeros((4, 100), dtype=bool)
        for row, size in enumerate((49, 50, 99, 100)):
            mask[row, :size] = True
        # Separate the rows so diagonal connectivity cannot join patches.
        mask = np.repeat(mask, 2, axis=0)
        mask[1::2] = False
        result = ana.connected_summary(mask)
        self.assertEqual([result[f"pixels_c{i}"] for i in range(5)], [0, 49, 149, 100, 0])
        self.assertEqual(result["pixels_ge100"], 100)

    def test_local_sd_uses_only_available_edge_pixels(self):
        values = np.array([[0., 2.], [4., 6.]])
        np.testing.assert_allclose(ana.local_sd_map(values, 3), np.std(values))

    def test_null_replicates_have_unique_ids(self):
        from unittest.mock import MagicMock, patch
        source = MagicMock()
        source.__enter__.return_value.read.return_value = np.arange(16).reshape(4, 4)
        with patch.object(ana.rasterio, "open", return_value=source, create=True):
            rows = ana.process_null_chip(("chip", ".", 3, 2))
        self.assertEqual(len(rows), 3 * len(ana.BINS))
        self.assertEqual({(r["layout"], r["rep"]) for r in rows},
                         {("observed", 0), ("shuffled", 0), ("shuffled", 1)})

    def test_population_and_null_weighting(self):
        chips, bins, null = [], [], []
        for index, values in enumerate((np.array([[0., 0.], [0., 100.]]),
                                        np.array([[0., 200.], [200., 200.]]))):
            chip, rows = ana.analyze_array(values)
            chip.update(chip_id=str(index), split="test")
            chips.append(chip)
            for row in rows:
                row.update(chip_id=str(index), split="test")
                bins.append(row)
                null.append({**row, "layout": "observed", "moran_raw": chip["moran_raw"],
                             "moran_log1p": chip["moran_log1p"]})
        population, _ = ana.population_summary(chips, bins, ["test"])
        null_summary = ana.null_summary(null)
        p = next(r for r in population if r["bin_id"] == "exact0")
        n = next(r for r in null_summary if r["bin_id"] == "exact0" and r["layout"] == "observed")
        selected = [r for r in bins if r["bin_id"] == "exact0"]
        self.assertAlmostEqual(p["mean_local_sd3_mg_ha"], sum(r["local_sd3_sum"] for r in selected) / 4)
        self.assertAlmostEqual(n["mean_local_sd3_mg_ha"], sum(r["local_sd3_sum"] / r["pixels"] for r in selected) / 2)
        self.assertNotAlmostEqual(p["mean_local_sd3_mg_ha"], n["mean_local_sd3_mg_ha"])

    def test_moran_and_local_sd_behave_for_clustered_vs_checkerboard(self):
        clustered = np.zeros((16, 16), dtype=np.float32)
        clustered[:8] = 100
        checker = np.indices((16, 16)).sum(axis=0) % 2 * 100.0
        self.assertGreater(ana.morans_i(clustered), 0.8)
        self.assertLess(ana.morans_i(checker), -0.5)
        sd = ana.local_sd_map(clustered, 3)
        self.assertEqual(sd[4, 4], 0.0)
        self.assertAlmostEqual(sd[7, 4], 100 * (2 ** 0.5) / 3, places=5)

    def test_distribution_cdf_zero_dot_and_strict_threshold(self):
        from pathlib import Path
        from unittest.mock import patch
        import pandas as pd
        hist = np.zeros(20001, dtype=int)
        hist[0], hist[1], hist[100] = 2, 1, 1  # 0, 0.5, 1, 100
        dist = {split: {"pixel_count": 4, "exact0_percent": 25.0} for split in ("train", "test")}
        raw = {split: (hist, 1, 4) for split in dist}
        summary = [{"split": "test", "bin_id": bid, **{f"mean_local_sd{k}_mg_ha": 0 for k in (3, 5, 9, 15)}}
                   for bid in ("exact0", "pos0_50", "b50_100", "b150_200", "b250_300")]
        chips = pd.DataFrame([{"split": "test", "moran_raw": 0., "moran_log1p": 0.}])
        with patch.object(ana.plt.Figure, "savefig"), patch.object(ana.plt, "close"):
            ana.plot_distribution_scales(dist, raw, summary, chips, Path("."))
            fig = ana.plt.gcf()
            ax = fig.axes[1]
            self.assertEqual(list(ax.collections[0].get_offsets()[0]), [0, 25])
            self.assertEqual(ax.lines[0].get_xdata()[0], 1)
            self.assertEqual(ax.lines[0].get_ydata()[0], 50)
            self.assertEqual(ax.lines[0].get_ydata()[99], 75)
        ana.plt.close(fig)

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
            argv = ["analyze_biomassters_spatial_clusters.py", "--project", str(root), "--output", str(out), "--workers", "1", "--null-chips", "2", "--permutations", "2"]
            with patch.object(sys, "argv", argv):
                ana.main()
            self.assertTrue((out / "01_referenced_four_chips_spatial_structure.png").is_file())
            self.assertTrue((out / "03_cluster_moran_variance_summary.pdf").is_file())
            self.assertTrue((out / "05_value_distribution_and_local_sd_scales.png").is_file())
            self.assertTrue((out / "metadata.json").is_file())
            import pandas as pd
            null = pd.read_csv(out / "spatial_shuffle_per_chip_per_bin_metrics.csv.gz")
            self.assertEqual(set(null[null.layout == "shuffled"].rep), {0, 1})
            self.assertEqual(len(null), 2 * 3 * len(ana.BINS))
            summary = pd.read_csv(out / "referenced_four_chips_summary.csv")
            self.assertIn("b0_100_pixel_share_in_ge100px_patches_percent", summary.columns)


if __name__ == "__main__":
    unittest.main()
