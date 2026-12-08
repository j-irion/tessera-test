import unittest
import numpy as np
import torch

from plot_biomassters_embeddings import encoder_state, pooled_features, sample_indices


class EmbeddingPlotTest(unittest.TestCase):
    def test_sample_is_unique_and_reproducible(self):
        indices = sample_indices(100, 25, 234)
        np.testing.assert_array_equal(indices, sample_indices(100, 25, 234))
        self.assertEqual(len(set(indices)), 25)
        with self.assertRaises(ValueError):
            sample_indices(3, 4, 234)

    def test_extracts_only_encoder_weights(self):
        state = encoder_state({"model": {"encoder.layer.weight": torch.tensor([2]), "decoder.layer.weight": torch.tensor([3])}})
        self.assertEqual(list(state), ["layer.weight"])
        self.assertEqual(state["layer.weight"].item(), 2)
        with self.assertRaises(ValueError):
            encoder_state({"model": {"decoder.weight": torch.ones(1)}})

    def test_spatial_pooling_and_normalization(self):
        class Encoder:
            def __call__(self, _):
                return [torch.tensor([[[[3., 3.]], [[4., 4.]]]])]
        torch.testing.assert_close(pooled_features(Encoder(), torch.zeros(1)), torch.tensor([[0.6, 0.8]]))


if __name__ == "__main__":
    unittest.main()
