import math
import unittest
import torch

from evaluate_biomassters_bins import bin_sums, result_for


class BiomassBinsTest(unittest.TestCase):
    def test_exact_boundaries_and_pixel_weighted_rmse(self):
        target = torch.tensor([0., 99., 100., 199., 200., 299., 300., 399., 400., 500.])
        prediction = target + torch.arange(1., 11.)
        counts, errors = bin_sums(prediction, target)
        self.assertEqual(counts.tolist(), [2, 2, 2, 2, 2])
        self.assertEqual(errors.tolist(), [5., 25., 61., 113., 181.])
        result = result_for(counts, errors, math.sqrt(385/10))
        self.assertAlmostEqual(result["bin_rmse"][0], math.sqrt(2.5))
        with self.assertRaises(ValueError):
            result_for(counts, errors, 1.)
        with self.assertRaises(ValueError):
            bin_sums(torch.tensor([0.]), torch.tensor([-1.]))
        with self.assertRaises(ValueError):
            bin_sums(torch.tensor([float("nan")]), torch.tensor([0.]))


if __name__ == "__main__":
    unittest.main()
