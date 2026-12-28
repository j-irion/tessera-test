import unittest

import numpy as np
import torch

from evaluate_biomassters_teacher_residuals import batch_statistics, make_loader, sample_offsets, sample_ranks


class TeacherResidualTest(unittest.TestCase):
    def test_signed_bias_bin_edges_and_exact_match(self):
        target = torch.tensor([0., 50., 100., 150., 200., 250., 300., 400.])
        prediction = torch.tensor([1., 49., 100., 152., 199., 251., 300., 398.])
        _, _, bins, counts, stats = batch_statistics(prediction, target)
        self.assertEqual(bins.tolist(), [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(counts.tolist(), [2, 2, 2, 2])
        self.assertEqual(stats.tolist(), [[2., 2., 2., 2.], [0., 2., 0., -2.], [2., 4., 2., 4.],
                                          [1., 1., 1., 0.], [1., 0., 1., 1.]])
        with self.assertRaises(ValueError): batch_statistics(prediction, target - 1)
        with self.assertRaises(ValueError): batch_statistics(prediction[:-1], target)
        with self.assertRaises(ValueError): batch_statistics(prediction * float("nan"), target)

    def test_concurrent_loader_limits_batch_and_workers(self):
        data = make_loader(torch.utils.data.TensorDataset(torch.arange(5)), True)
        self.assertEqual(data.batch_size, 4); self.assertEqual(data.num_workers, 1)
        self.assertEqual(data.sampler.__class__.__name__, "SequentialSampler")

    def test_uniform_rank_sampling_is_reproducible_across_batches(self):
        a = sample_ranks([17, 11, 5, 3], n=4, seed=234)
        b = sample_ranks([17, 11, 5, 3], n=4, seed=234)
        for left, right, count in zip(a, b, (17, 11, 5, 3)):
            self.assertTrue(np.array_equal(left, right)); self.assertEqual(len(left), min(4, count))
            selected = []
            for start in range(0, count, 3):
                selected.extend((sample_offsets(left, start, min(3, count-start)) + start).tolist())
            self.assertEqual(selected, left.tolist())
        with self.assertRaises(ValueError): sample_ranks([0, 1, 2, 3])


if __name__ == "__main__": unittest.main()
