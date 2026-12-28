import math
import unittest

import numpy as np
import torch

from evaluate_biomassters_spring_mc_dropout import head, mc_head, summarize


class MCDropoutTest(unittest.TestCase):
    def test_online_mean_std_matches_explicit_draws(self):
        model = torch.nn.Module(); model.dropout = torch.nn.Dropout2d(.1)
        model.conv_reg = torch.nn.Conv2d(5, 1, 1, bias=True)
        model.eval(); model.dropout.train(); features = torch.rand(3, 5, 7, 7)
        torch.manual_seed(234); mean, std = mc_head(model, features, (8, 8), passes=30)
        torch.manual_seed(234); samples = torch.stack([head(model, features, (8, 8)) for _ in range(30)])
        torch.testing.assert_close(mean, samples.mean(dim=0), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(std, samples.std(dim=0, unbiased=True), rtol=1e-5, atol=1e-6)
        self.assertGreater(float(std.detach().max()), 0.)
        with self.assertRaises(ValueError): mc_head(model, features, (8, 8), passes=1)

    def test_all_pixel_error_correlation(self):
        uncertainty = np.array([1., 2., 4., 5.]); error = np.array([1., 3., 2., 7.]); det = np.array([2., 4., 6., 8.])
        totals = [len(error), sum(det**2), sum(error**2), sum(error), sum(uncertainty),
                  sum(uncertainty**2), sum(error**2), sum(uncertainty*error)]
        result = summarize(totals)
        self.assertEqual(result['pixels'], 4)
        self.assertAlmostEqual(result['mc_mean_rmse'], math.sqrt(np.mean(error**2)))
        self.assertAlmostEqual(result['mean_dropout_std'], np.mean(uncertainty))
        self.assertAlmostEqual(result['std_abs_error_pearson_r'], np.corrcoef(uncertainty, error)[0,1])
        with self.assertRaises(ValueError): summarize([0]*8)


if __name__ == '__main__': unittest.main()
