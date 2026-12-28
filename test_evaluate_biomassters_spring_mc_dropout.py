import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import evaluate_biomassters_spring_mc_dropout as mc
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

    def test_temporal_spec_uses_annual_stats_and_matched_march_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data = root/'paper'; data.mkdir()
            (data/'test_Data_list.csv').write_text('same chips\n')
            annual_test = root/'data/biomassters_year_seasons_01/students/test_Data_list.csv'
            annual_test.parent.mkdir(parents=True); annual_test.write_text('same chips\n')
            reference = root/'results/biomassters_bin_rmse_01/results.json'; reference.parent.mkdir(parents=True)
            reference.write_text(json.dumps({'bin_counts':[1, 2, 3, 4, 5]}))
            cfg = SimpleNamespace(data_mean=SimpleNamespace(optical=[1.]), data_std=SimpleNamespace(optical=[2.]))
            annual = SimpleNamespace(data_mean=SimpleNamespace(optical=[7.]), data_std=SimpleNamespace(optical=[8.]))
            with patch.object(mc, 'ROOT', root), patch.object(mc, 'DATA', data), \
                 patch.object(mc, 'annual_config', return_value=annual), patch.object(mc, 'configurations', return_value=cfg), \
                 patch.object(mc, 'load_spec', return_value=(None, None, root/'checkpoint', None, None)), \
                 patch.object(mc, 'instantiate', return_value=list(range(2773))):
                out = mc.temporal_spec('annual_march', 'dofa', 'full')
                self.assertEqual(out[0].data_mean.optical, [7.]); self.assertEqual(out[0].data_std.optical, [8.])
                self.assertEqual(out[3], [1, 2, 3, 9]); self.assertIsNone(out[4])
                annual_test.write_text('different chips\n')
                with self.assertRaises(ValueError): mc.temporal_spec('annual_march', 'dofa', 'full')
        with self.assertRaises(ValueError): mc.temporal_spec('one_month', 'resnet50', 'full')
        with self.assertRaises(ValueError): mc.temporal_spec('annual_year', 'dofa', 'random10')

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
