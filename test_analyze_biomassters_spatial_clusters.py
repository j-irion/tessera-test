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


if __name__ == "__main__":
    unittest.main()
