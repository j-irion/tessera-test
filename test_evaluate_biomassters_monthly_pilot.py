import unittest
from evaluate_biomassters_monthly_pilot import select_complete_chips


class MonthlyPilotTest(unittest.TestCase):
    def test_selects_complete_paired_chips_reproducibly(self):
        ids = ["a", "b", "c"]
        observations = [(i, m) for i in range(3) for m in range(12) if (i, m) != (2, 0)]
        chips, eligible = select_complete_chips(ids, observations, 2, 234)
        self.assertEqual(chips, ["a", "b"])
        self.assertEqual(eligible, 2)
        self.assertEqual((chips, eligible), select_complete_chips(ids, observations, 2, 234))
        with self.assertRaises(ValueError): select_complete_chips(ids, observations, 3, 234)
        with self.assertRaises(ValueError): select_complete_chips(ids, observations + [(0, 0)], 2, 234)


if __name__ == "__main__": unittest.main()
