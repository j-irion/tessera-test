"""Visualize a reproducibly selected validation prediction from the completed TerraMind teacher."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from plot_biomassters_stories import contrast, rgb_raw
from smoke_biomassters_teachers import SPECS

ROOT = Path.home() / "tessera-test/data"
DATA = ROOT / "biomassters_paper_01"
PANGAEA = Path.home() / "pangaea-bench"
OUTPUT = ROOT / "biomassters_teacher_example_01"
RUN = ROOT / "runs/biomassters_singlemonth_continue_01/terramind"


class ValidationDataset(Dataset):
    def __init__(self, dataset, preprocess):
        self.dataset, self.preprocess = dataset, preprocess

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        sample = self.preprocess(self.dataset[i])
        return sample["image"], sample["target"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    paths = [args.checkpoint.resolve()] if args.checkpoint else list(RUN.rglob("checkpoint__best.pth"))
    if len(paths) != 1 or not paths[0].is_file():
        raise ValueError("Expected one completed TerraMind checkpoint")
    encoder_name, _, _, bands = SPECS["terramind"]
    cfg = OmegaConf.load(PANGAEA / "configs/encoder" / (encoder_name + ".yaml"))
    cfg.input_bands = {"optical": bands}
    stats = json.loads((DATA / "ready.json").read_text())["statistics"]
    dataset_cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
    dataset_cfg.root_path = str(DATA); dataset_cfg.multi_temporal = 1; dataset_cfg.temp = 6
    dataset_cfg.data_mean.optical = stats["mean"]; dataset_cfg.data_std.optical = stats["std"]
    raw = instantiate(dataset_cfg, split="val")
    preprocess_cfg = OmegaConf.load(PANGAEA / "configs/preprocessing/cls_resize.yaml")
    preprocess = instantiate(preprocess_cfg.val, dataset_cfg=dataset_cfg, encoder_cfg=cfg, _recursive_=False)
    dataset = ValidationDataset(raw, preprocess)
    encoder = instantiate(cfg)
    model_cfg = OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml")
    model = instantiate(model_cfg, encoder=encoder, finetune=True)
    checkpoint = torch.load(paths[0], map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    epoch = int(checkpoint["epoch"])
    del checkpoint
    model = model.cuda().eval()
    output.mkdir(parents=True, exist_ok=False)
    mse = []
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for image, targets in loader:
            image = {k: v.cuda() for k, v in image.items()}
            targets = targets.cuda()
            prediction = model(image, output_shape=targets.shape[-2:]).squeeze(1)
            if prediction.shape != targets.shape or not torch.isfinite(prediction).all() or not torch.isfinite(targets).all():
                raise ValueError("Invalid validation prediction or target")
            mse.extend(torch.mean((prediction-targets)**2, dim=(-2, -1)).cpu().tolist())
            if len(mse) % 200 == 0 or len(mse) == len(dataset):
                print(f"Validation chips: {len(mse)}/{len(dataset)}", flush=True)
        idx = int(np.argsort(mse)[len(mse)//2])
        image, labels = dataset[idx]
        pred = model({k: v.unsqueeze(0).cuda() for k, v in image.items()}, output_shape=labels.shape[-2:]).squeeze().cpu().numpy()
    labels = labels.numpy(); error = pred - labels
    chip = str(raw.id_list.iloc[idx]); rmse = float(np.sqrt(np.mean(error**2, dtype=np.float64)))
    if not np.isclose(rmse**2, mse[idx], rtol=1e-4):
        raise ValueError("Repeat prediction disagrees with validation scan")
    with np.load(ROOT / "biomassters_dataset_structure_02/statistics.npz") as d:
        vmax = float(np.quantile(d["pixel_samples"], .99))
    error_limit = float(np.quantile(np.abs(error), .99))
    rgb = contrast([rgb_raw(DATA / "train_features" / f"{chip}_S2_06.tif")])[0]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), layout="constrained")
    axes[0].imshow(rgb); axes[0].set_title("March Sentinel-2")
    im = axes[1].imshow(labels, cmap="viridis", vmin=0, vmax=vmax); axes[1].set_title("Reference biomass")
    axes[2].imshow(pred, cmap="viridis", vmin=0, vmax=vmax); axes[2].set_title("TerraMind prediction")
    err = axes[3].imshow(error, cmap="RdBu_r", vmin=-error_limit, vmax=error_limit); axes[3].set_title("Prediction − reference")
    for ax in axes: ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes[1:3], label="Biomass (Mg/ha)", extend="both", shrink=.7)
    fig.colorbar(err, ax=axes[3], label="Error (Mg/ha)", extend="both", shrink=.7)
    fig.suptitle(f"Validation example: TerraMind prediction · chip {chip} · pixel RMSE {rmse:.1f} Mg/ha", fontsize=13, fontweight="bold")
    fig.text(.5, -.03, "Median per-chip RMSE among March validation chips · original best-validation checkpoint · red: overprediction; blue: underprediction\nDisplay scales capped at reference training-pixel 99th percentile and this chip's 99th-percentile absolute error; metrics use unclipped values.", ha="center", fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"biomassters_teacher_validation_example.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(output / "validation_example.npz", chip_id=chip, target=labels, prediction=pred,
                        validation_chip_rmse=np.sqrt(mse))
    (output / "metadata.json").write_text(json.dumps({"chip_id": chip, "chip_rmse": rmse,
        "validation_pixel_rmse": float(np.sqrt(np.mean(mse))), "n_validation_chips": len(mse),
        "checkpoint": str(paths[0]), "checkpoint_epoch": epoch}, indent=2) + "\n")
    print(f"Saved figures in {output}; validation RMSE={np.sqrt(np.mean(mse)):.3f}; median chip={chip}, RMSE={rmse:.3f}", flush=True)


if __name__ == "__main__":
    main()
