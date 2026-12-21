import unittest
from collections import Counter

from biomassters_year_seasons import SEASONS
from prepare_biomassters_year_matched import select_observations


class YearMatchedTest(unittest.TestCase):
    def test_exact_budget_balancing_chip_coverage_and_reproducibility(self):
        observations = [(chip, month) for chip in range(20) for month in (0, 3, 6, 9)]
        quotas = {s: 15 for s in SEASONS}
        indices = select_observations(observations, 20, quotas)
        self.assertEqual(indices, select_observations(observations, 20, quotas))
        self.assertEqual(len(indices), 60)
        self.assertEqual(len(set(indices)), 60)
        self.assertEqual({observations[i][0] for i in indices}, set(range(20)))
        months = Counter(observations[i][1] for i in indices)
        self.assertEqual(months, {0: 15, 3: 15, 6: 15, 9: 15})

    def test_rejects_missing_chip_duplicates_and_impossible_quota(self):
        with self.assertRaises(ValueError):
            select_observations([(0, 0), (0, 3), (0, 6), (0, 9)], 2, {s: 1 for s in SEASONS})
        with self.assertRaises(ValueError):
            select_observations([(0, 0), (0, 0)], 1, {s: 1 for s in SEASONS})
        with self.assertRaises(ValueError):
            select_observations([(0, 0), (0, 3), (0, 6), (0, 9)], 1, {s: 2 for s in SEASONS})


if __name__ == "__main__":
    unittest.main()
