import unittest
import numpy as np

from plot_biomassters_season_differences import SEASONS, paired_distances


class SeasonalDifferencesTest(unittest.TestCase):
    def test_pairs_by_chip_and_season(self):
        rows = [{"split": "test", "chip_id": f"{i:08x}", "season": s} for i in range(150) for s in SEASONS]
        f = np.tile(np.array([[1., 0.], [1., 0.], [0., 1.], [1., 1.]]), (150, 1))
        result = paired_distances(f, rows)
        np.testing.assert_allclose(result["winter"], 0)
        np.testing.assert_allclose(result["summer"], 1)
        np.testing.assert_allclose(result["autumn"], 1 - 1 / np.sqrt(2))
        bad = rows.copy(); bad[-1] = {**bad[-1], "season": "winter"}
        with self.assertRaises(ValueError): paired_distances(f, bad)
        with self.assertRaises(ValueError): paired_distances(f[:-1], rows)


if __name__ == "__main__": unittest.main()
