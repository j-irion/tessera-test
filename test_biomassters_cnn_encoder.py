import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from omegaconf import OmegaConf

from biomassters_cnn_encoder import TimmCNNEncoder
from smoke_biomassters_teachers import SPECS, encoder_config_path


class FakeFeatureInfo:
    def channels(self): return [4, 4, 4, 4]


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__(); self.projection = nn.Conv2d(3, 4, 1); self.feature_info = FakeFeatureInfo()

    def forward(self, image): return [self.projection(image)] * 4


class CNNEncoderTest(unittest.TestCase):
    def test_features_and_explicit_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            weight = Path(tmp) / "weights.safetensors"
            with patch("biomassters_cnn_encoder.timm.create_model", side_effect=lambda *a, **k: FakeBackbone()) as create:
                model = TimmCNNEncoder("test", {"optical": ["B4", "B3", "B2"]}, 256, [0, 1, 2, 3], str(weight))
                out = model({"optical": torch.ones(2, 3, 1, 8, 8)})
                self.assertEqual(len(out), 4); self.assertEqual(out[0].shape, (2, 4, 8, 8))
                self.assertTrue(model.pyramid_output); self.assertEqual(model.output_dim, [4, 4, 4, 4])
                with self.assertRaises(FileNotFoundError): model.load_encoder_weights(logging.getLogger("test"))
                weight.touch(); model.load_encoder_weights(logging.getLogger("test"))
                self.assertFalse(create.call_args_list[0].kwargs["pretrained"])
                self.assertTrue(create.call_args_list[1].kwargs["pretrained"])
                self.assertEqual(create.call_args_list[1].kwargs["pretrained_cfg_overlay"], {"file": str(weight)})

    def test_specs_use_project_rgb_configs(self):
        for model in ("convnext_xl", "resnet50"):
            encoder, batch, lr, bands = SPECS[model]
            self.assertTrue(encoder_config_path(encoder).is_file())
            self.assertEqual(OmegaConf.load(encoder_config_path(encoder)).input_size, 256 if model == "convnext_xl" else 224)
            self.assertEqual((batch, lr, bands), (4, 1e-5, ["B4", "B3", "B2"]))


if __name__ == "__main__": unittest.main()
