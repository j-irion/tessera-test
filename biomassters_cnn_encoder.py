"""Project-specific timm CNN adapter for PANGAEA dense regression."""
from pathlib import Path

import timm
import torch

from pangaea.encoders.base import Encoder


class TimmCNNEncoder(Encoder):
    def __init__(self, model_name, input_bands, input_size, output_layers, encoder_weights):
        channels = sum(len(bands) for bands in input_bands.values())
        kwargs = {"in_chans": channels, "features_only": True, "out_indices": tuple(output_layers)}
        backbone = timm.create_model(model_name, pretrained=False, **kwargs)
        output_dim = list(backbone.feature_info.channels())
        super().__init__(model_name=model_name, input_bands=input_bands, input_size=input_size,
                         embed_dim=output_dim[-1], output_layers=output_layers, output_dim=output_dim,
                         multi_temporal=False, multi_temporal_output=False, pyramid_output=True,
                         encoder_weights=encoder_weights, download_url="")
        self.backbone = backbone
        self._create_kwargs = kwargs

    def forward(self, image):
        tensor = torch.cat([image[k].squeeze(2) for k in image], dim=1)
        return list(self.backbone(tensor))

    def load_encoder_weights(self, logger):
        if not Path(self.encoder_weights).is_file():
            raise FileNotFoundError(f"Missing verified pretrained weights: {self.encoder_weights}")
        self.backbone = timm.create_model(self.model_name, pretrained=True,
                                          pretrained_cfg_overlay={"file": str(self.encoder_weights)},
                                          **self._create_kwargs)
        logger.info("Loaded pretrained %s from %s", self.model_name, self.encoder_weights)
