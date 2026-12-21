import unittest
import numpy as np

from redesign_biomassters_seasonal_figures import SEASONS, cdf, validate_umap


class RedesignTest(unittest.TestCase):
    def test_cdf_uses_strict_thresholds(self):
        self.assertTrue(np.array_equal(cdf(np.array([2, 2, 4])), np.array([25., 50.])))
        with self.assertRaises(ValueError): cdf(np.zeros(3))

    def test_umap_requires_paired_disjoint_chips(self):
        rows = []
        for split, prefix in (("train", "a"), ("test", "b")):
            for i in range(150):
                for season in SEASONS:
                    rows.append({"split": split, "chip_id": f"{prefix}{i}", "season": season})
        validate_umap(np.zeros((1200, 2)), rows)
        rows[-1]["season"] = "winter"
        with self.assertRaises(ValueError): validate_umap(np.zeros((1200, 2)), rows)


if __name__ == "__main__": unittest.main()
