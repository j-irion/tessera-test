"""BioMassters optical time-series adapter and masked-mean regression decoder."""
from pathlib import Path

import numpy as np
import rasterio
import tifffile
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from pangaea.datasets.biomassters import BioMassters
from pangaea.decoders.upernet import RegUPerNet
from pangaea.engine.data_preprocessor import Preprocessor


class TemporalBioMassters(BioMassters):
    def __getitem__(self, index):
        chip = str(self.id_list.iloc[index])
        images, available = [], []
        for month in range(self.multi_temporal):
            path = Path(self.dir_features) / f"{chip}_S2_{month:02d}.tif"
            present = path.is_file()
            image = tifffile.imread(path) if present else np.zeros((self.img_size, self.img_size, 11), dtype=np.float32)
            if image.shape != (self.img_size, self.img_size, 11) or not np.isfinite(image).all():
                raise ValueError(f"Invalid optical imagery: {path}")
            images.append(image); available.append(present)
        if not any(available):
            raise ValueError(f"No optical observations for {chip}")
        with rasterio.open(Path(self.dir_labels) / f"{chip}_agbm.tif") as label:
            target = label.read(1, masked=True)
            if np.ma.getmaskarray(target).any() or not np.isfinite(target.data).all():
                raise ValueError(f"Invalid biomass labels for {chip}")
        optical = np.moveaxis(np.stack(images).astype(np.float32), -1, 0)
        return {"image": {"optical": torch.from_numpy(optical)}, "target": torch.from_numpy(target.data).float(),
                "metadata": {"optical_available": np.asarray(available, dtype=bool)}}


class TemporalPreprocessor(Preprocessor):
    def __call__(self, data):
        available = torch.as_tensor(data["metadata"]["optical_available"], dtype=torch.float32)
        data = super().__call__(data)
        image = data["image"]["optical"]
        mask = available[None, :, None, None].expand(1, -1, image.shape[-2], image.shape[-1])
        data["image"]["optical"] = torch.cat((image, mask), dim=0)
        return data


class TemporalUPerNet(RegUPerNet):
    """Share the trainable encoder across months; average only available feature maps."""
    def forward(self, img, output_shape=None):
        sequence = img["optical"]
        images = sequence[:, :-1]
        valid = sequence[:, -1, :, 0, 0].bool()
        if not valid.any(dim=1).all():
            raise ValueError("A sample has no available optical months")
        totals = None
        for month in range(images.shape[2]):
            indices = valid[:, month].nonzero(as_tuple=True)[0]
            if indices.numel() == 0:
                continue
            frame = images[indices, :, month].unsqueeze(2)
            if self.training and self.finetune:
                outputs = checkpoint(lambda x: self.encoder({"optical": x}), frame, use_reentrant=False)
            elif self.finetune:
                outputs = self.encoder({"optical": frame})
            else:
                with torch.no_grad():
                    outputs = self.encoder({"optical": frame})
            if totals is None:
                totals = [feature.new_zeros((images.shape[0], *feature.shape[1:])) for feature in outputs]
            totals = [total.index_add(0, indices, feature) for total, feature in zip(totals, outputs)]
        counts = valid.sum(dim=1).view(-1, 1, 1, 1)
        features = [total / counts for total in totals]
        feat = self.neck(features)
        feat = self._forward_feature(feat)
        feat = self.dropout(feat)
        output = torch.relu(self.conv_reg(feat))
        if output_shape is None:
            output_shape = images.shape[-2:]
        return F.interpolate(output, size=output_shape, mode="bilinear", align_corners=False)
