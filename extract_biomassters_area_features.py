"""Extract matched validation-area features from pretrained and fine-tuned encoders."""
import json
import logging
from pathlib import Path

import numpy as np
import rasterio
import tifffile
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from plot_biomassters_embeddings import BASELINE_RUNS, DATA, PANGAEA, encoder_state, sample_indices
from smoke_biomassters_teachers import SPECS

OUTPUT = Path.home() / "tessera-test/data/biomassters_area_features_01"
GRID = 14
PER_CHIP = 16
SEED = 234


def area_means(values):
    """Average the original grids after the encoder's 256-to-224 resize."""
    if values.ndim != 4 or values.shape[-2:] != (256, 256):
        raise ValueError("Expected NCHW 256x256 data")
    resized = F.interpolate(values.float(), size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return F.avg_pool2d(resized, kernel_size=16, stride=16)


class Sample(Dataset):
    def __init__(self, dataset, preprocess, indices):
        self.dataset, self.preprocess, self.indices = dataset, preprocess, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.preprocess(self.dataset[int(self.indices[i])])["image"]["optical"], i


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    stats = json.loads((DATA / "ready.json").read_text())["statistics"]
    data_cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
    data_cfg.root_path = str(DATA); data_cfg.multi_temporal = 1; data_cfg.temp = 6
    data_cfg.data_mean.optical = stats["mean"]; data_cfg.data_std.optical = stats["std"]
    raw = instantiate(data_cfg, split="val")
    selected = sample_indices(len(raw), 200, SEED)
    chip_ids = np.asarray(raw.id_list.astype(str), dtype="U8")[selected]
    rng = np.random.default_rng(SEED)
    positions = np.stack([rng.choice(GRID*GRID, PER_CHIP, replace=False) for _ in selected])
    OUTPUT.mkdir(parents=True, exist_ok=False)
    biomass = []; ndvi = []
    for i, chip in enumerate(chip_ids):
        with rasterio.open(DATA / "train_agbm" / f"{chip}_agbm.tif") as src:
            y = src.read(1, masked=True)
            if y.shape != (256, 256) or np.ma.getmaskarray(y).any() or not np.isfinite(y.data).all():
                raise ValueError(f"Invalid biomass target {chip}")
        image = tifffile.imread(DATA / "train_features" / f"{chip}_S2_06.tif")
        if image.shape != (256, 256, 11) or not np.isfinite(image).all():
            raise ValueError(f"Invalid optical image {chip}")
        y_grid = area_means(torch.from_numpy(y.data.copy())[None, None]).numpy().ravel()
        red_nir = torch.from_numpy(image[:, :, [2, 6]].copy()).permute(2, 0, 1)[None]
        red, nir = area_means(red_nir).numpy()[0].reshape(2, -1)
        denom = nir + red
        index = np.divide(nir-red, denom, out=np.full_like(denom, np.nan), where=denom > 0)
        biomass.append(y_grid[positions[i]]); ndvi.append(index[positions[i]])
    biomass = np.asarray(biomass).ravel(); ndvi = np.asarray(ndvi).ravel()
    if not np.isfinite(biomass).all():
        raise ValueError("Non-finite area biomass")
    np.savez_compressed(OUTPUT / "areas.npz", chip_ids=chip_ids, validation_indices=selected, positions=positions,
                        biomass=biomass, ndvi=ndvi, area_chip_index=np.repeat(np.arange(len(selected)), PER_CHIP))
    print(f"Selected {len(biomass)} areas across {len(selected)} validation chips", flush=True)
    for name in ("ssl4eo", "dofa", "terramind"):
        encoder_name, _, _, bands = SPECS[name]
        cfg = OmegaConf.load(PANGAEA / "configs/encoder" / (encoder_name + ".yaml")); cfg.input_bands = {"optical": bands}
        if int(cfg.input_size) != 224:
            raise ValueError(f"Unexpected encoder input size for {name}: {cfg.input_size}")
        preprocess_cfg = OmegaConf.load(PANGAEA / "configs/preprocessing/cls_resize.yaml")
        preprocess = instantiate(preprocess_cfg.val, dataset_cfg=data_cfg, encoder_cfg=cfg, _recursive_=False)
        loader = DataLoader(Sample(raw, preprocess, selected), batch_size=4, num_workers=2, pin_memory=True)
        for stage in ("pretrained", "finetuned"):
            free, _ = torch.cuda.mem_get_info()
            if free < 8 * 1024**3:
                raise RuntimeError("Less than 8 GiB GPU memory free; stopping to protect existing training")
            model = instantiate(cfg)
            if stage == "pretrained":
                model.load_encoder_weights(logging.getLogger(name))
            else:
                checkpoints = list((BASELINE_RUNS / name).rglob("checkpoint__best.pth"))
                if len(checkpoints) != 1:
                    raise ValueError(f"Expected one completed checkpoint for {name}")
                checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
                model.load_state_dict(encoder_state(checkpoint), strict=True)
                print(f"{name} fine-tuned checkpoint epoch {checkpoint['epoch']}", flush=True)
                del checkpoint
            model = model.cuda().eval(); outputs = []
            with torch.inference_mode():
                for images, batch_indices in loader:
                    f = model({"optical": images.cuda(non_blocking=True)[:, :, 0]})[-1]
                    if f.ndim != 4 or f.shape[-2:] != (GRID, GRID):
                        raise ValueError(f"Unexpected {name} feature shape {tuple(f.shape)}")
                    f = f.permute(0, 2, 3, 1).reshape(len(images), GRID*GRID, -1)
                    indexes = torch.as_tensor(positions[batch_indices.numpy()], device=f.device)
                    f = f.gather(1, indexes[..., None].expand(-1, -1, f.shape[-1]))
                    if not torch.isfinite(f).all() or torch.any(torch.linalg.vector_norm(f, dim=-1) == 0):
                        raise ValueError(f"Invalid {name} features")
                    outputs.append(F.normalize(f.float(), dim=-1).cpu().numpy())
            features = np.concatenate(outputs).reshape(len(biomass), -1)
            np.savez_compressed(OUTPUT / f"{name}_{stage}.npz", features=features)
            print(f"Saved {name} {stage} {features.shape}", flush=True)
            del model, outputs
            torch.cuda.empty_cache()
    (OUTPUT / "metadata.json").write_text(json.dumps({"split": "validation", "chips": len(chip_ids), "areas_per_chip": PER_CHIP,
        "seed": SEED, "feature_grid": [GRID, GRID], "encoder_input": [224, 224], "reference_shape": [256, 256],
        "ndvi": "(mean B8 - mean B4) / (mean B8 + mean B4) after resize and area averaging",
        "checkpoint_source": str(BASELINE_RUNS)}, indent=2) + "\n")
    print(f"Saved all area features in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
