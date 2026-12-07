import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
import tifffile
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from rasterio.transform import from_origin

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

    def test_missing_month_mask_survives_preprocessing(self):
        root = Path.home() / "pangaea-bench"
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "train_features").mkdir(); (data / "train_agbm").mkdir()
            (data / "train_Data_list.csv").write_text("chip_id\nabc12345\n")
            for month in (0, 11):
                tifffile.imwrite(data / "train_features" / f"abc12345_S2_{month:02d}.tif",
                                 np.ones((256, 256, 11), dtype=np.uint16))
            with rasterio.open(data / "train_agbm/abc12345_agbm.tif", "w", driver="GTiff", height=256,
                               width=256, count=1, dtype="float32", transform=from_origin(1, 1, 1, 1)) as label:
                label.write(np.ones((256, 256), np.float32), 1)
            cfg = OmegaConf.load(root / "configs/dataset/biomassters.yaml")
            cfg._target_ = "biomassters_temporal.TemporalBioMassters"
            cfg.root_path = str(data); cfg.multi_temporal = 12
            cfg.data_mean.optical = [0.] * 11; cfg.data_std.optical = [1.] * 11
            dataset = instantiate(cfg, split="train")
            enc = OmegaConf.load(root / "configs/encoder/ssl4eo_mae_optical_vitl.yaml")
            pre = OmegaConf.load(root / "configs/preprocessing/cls_resize.yaml")
            pre.train._target_ = "biomassters_temporal.TemporalPreprocessor"
            transform = instantiate(pre.train, dataset_cfg=cfg, encoder_cfg=enc, _recursive_=False)
            optical = transform(dataset[0])["image"]["optical"]
            self.assertEqual(tuple(optical.shape), (14, 12, 224, 224))
            torch.testing.assert_close(optical[-1, :, 0, 0], torch.tensor([1.] + [0.] * 10 + [1.]))

    def test_rejects_all_missing_months(self):
        stub = SimpleNamespace()
        with self.assertRaises(ValueError):
            TemporalUPerNet.forward(stub, {"optical": torch.zeros((1, 2, 12, 2, 2))})


if __name__ == "__main__":
    unittest.main()
