import unittest
from pathlib import Path

from benchmark_terramind_single_scene import COUNTS, REGIONS, sample_paths
from train_hybiomass import split_for_tile


class SampleTest(unittest.TestCase):
    def test_stratified_deterministic_and_tile_disjoint(self):
        paths = [Path(f"data/prepared/{region}/{tile:05d}/{patch:03d}.npz")
                 for region in REGIONS for tile in range(500) for patch in range(2)]
        selected = sample_paths(paths)
        self.assertEqual(selected, sample_paths(reversed(paths)))
        self.assertEqual(len(selected), 49)
        for region in REGIONS:
            for split, expected in COUNTS.items():
                group = [p for r, s, p in selected if r == region and s == split]
                self.assertEqual(len(group), expected)
                self.assertEqual(len({p.parent.name for p in group}), expected)
                self.assertTrue(all(split_for_tile(p.parent.name, 42) == split for p in group))


if __name__ == "__main__":
    unittest.main()
