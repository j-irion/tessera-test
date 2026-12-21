import unittest
import numpy as np

from plot_biomassters_season_cdf import pixel_histogram, seasonal_members
from plot_biomassters_season_umap import choose_observations


class SeasonalPlotsTest(unittest.TestCase):
    def test_histogram_counts_zero_boundaries_and_overflow(self):
        image = np.zeros((256, 256), dtype=np.float32)
        image.flat[:4] = [1.9, 2, 499.9, 500]
        hist = pixel_histogram(image)
        self.assertEqual(hist[0], image.size - 3)
        self.assertEqual(hist[1], 1)
        self.assertEqual(hist[249], 1)
        self.assertEqual(hist[250], 1)
        self.assertEqual(hist.sum(), image.size)

    def test_sample_is_paired_disjoint_and_reproducible(self):
        ids = {"train": {"a", "b", "c"}, "test": {"d", "e", "f"}}
        observed = {s: {(chip, m) for chip in chips for m in (0, 3, 6, 9)} for s, chips in ids.items()}
        observed["train"].remove(("c", 3))
        members = seasonal_members(ids, observed)
        self.assertEqual(members["train"]["winter"], {"a", "b"})
        rows = choose_observations(ids, observed, 2, 234)
        self.assertEqual(rows, choose_observations(ids, observed, 2, 234))
        self.assertEqual(len(rows), 16)
        for split in ids:
            chips = {r["chip_id"] for r in rows if r["split"] == split}
            self.assertEqual(len(chips), 2)
            for chip in chips:
                self.assertEqual({r["season"] for r in rows if r["chip_id"] == chip}, {"winter", "spring", "summer", "autumn"})
        self.assertFalse(any(r["chip_id"] == "c" for r in rows))


if __name__ == "__main__": unittest.main()
