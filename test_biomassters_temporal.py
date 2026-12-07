import unittest
from types import SimpleNamespace

import torch

from biomassters_temporal import TemporalUPerNet


class TemporalAggregationTest(unittest.TestCase):
    def test_masks_missing_months_per_sample_and_backpropagates(self):
        encoder = torch.nn.Conv2d(1, 1, 1, bias=False)
        with torch.no_grad():
            encoder.weight.fill_(1)

        class FakeEncoder(torch.nn.Module):
            def forward(self, image):
                return [encoder(image["optical"].squeeze(2))]

        stub = SimpleNamespace(training=True, finetune=True, encoder=FakeEncoder(),
                               neck=lambda features: features[0], _forward_feature=lambda features: features,
                               dropout=torch.nn.Identity(), conv_reg=torch.nn.Identity())
        images = torch.tensor([[[[[2., 2.], [2., 2.]], [[100., 100.], [100., 100.]]]],
                               [[[[4., 4.], [4., 4.]], [[6., 6.], [6., 6.]]]]])
        mask = torch.tensor([[[[[1., 1.], [1., 1.]], [[0., 0.], [0., 0.]]]],
                             [[[[1., 1.], [1., 1.]], [[1., 1.], [1., 1.]]]]])
        sequence = torch.cat((images, mask), dim=1).requires_grad_()
        result = TemporalUPerNet.forward(stub, {"optical": sequence}, output_shape=(2, 2))
        torch.testing.assert_close(result[:, 0, 0, 0], torch.tensor([2., 5.]))
        result.sum().backward()
        self.assertEqual(sequence.grad[0, 0, 1].abs().sum().item(), 0)
        self.assertGreater(sequence.grad[1, 0, 1].abs().sum().item(), 0)
        self.assertIsNotNone(encoder.weight.grad)

    def test_rejects_all_missing_months(self):
        stub = SimpleNamespace()
        with self.assertRaises(ValueError):
            TemporalUPerNet.forward(stub, {"optical": torch.zeros((1, 2, 12, 2, 2))})


if __name__ == "__main__":
    unittest.main()
