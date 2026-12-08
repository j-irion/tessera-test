"""Visualize pooled pretrained BioMassters chip features and reference biomass."""
import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
import umap
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from smoke_biomassters_teachers import SPECS

ROOT = Path.home() / "tessera-test"
PANGAEA = Path.home() / "pangaea-bench"
DATA = ROOT / "data/biomassters_paper_01"
PRETRAINED = ROOT / "data/biomassters_embedding_visualization_01"
BASELINE_RUNS = ROOT / "data/runs/biomassters_singlemonth_continue_01"


def encoder_state(checkpoint):
    prefix = "encoder."
    state = {key[len(prefix):]: value for key, value in checkpoint["model"].items() if key.startswith(prefix)}
    if not state:
        raise ValueError("Checkpoint contains no encoder weights")
    return state


def sample_indices(total, count, seed):
    if not 2 <= count <= total:
        raise ValueError("Sample size must be between 2 and the training-set size")
    return np.sort(np.random.default_rng(seed).choice(total, size=count, replace=False))


def pooled_features(encoder, image):
    outputs = encoder({"optical": image})
    features = outputs[-1]
    if features.ndim != 4:
        raise ValueError(f"Expected spatial features, got {tuple(features.shape)}")
    return F.normalize(features.float().mean(dim=(-2, -1)), dim=1)


class Sample(Dataset):
    def __init__(self, dataset, preprocess, indices):
        self.dataset, self.preprocess, self.indices = dataset, preprocess, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        data = self.preprocess(self.dataset[int(self.indices[index])])
        return data["image"]["optical"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=234)
    parser.add_argument("--fine-tuned", action="store_true", help="Use completed BioMassters teacher checkpoints")
    args = parser.parse_args()
    output = ROOT / ("data/biomassters_embedding_finetuned_01" if args.fine_tuned
                     else "data/biomassters_embedding_visualization_01")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no visualization was started")
    stats = json.loads((DATA / "ready.json").read_text())["statistics"]
    dataset_cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
    dataset_cfg.root_path = str(DATA); dataset_cfg.multi_temporal, dataset_cfg.temp = 1, 6
    dataset_cfg.data_mean.optical, dataset_cfg.data_std.optical = stats["mean"], stats["std"]
    raw = instantiate(dataset_cfg, split="train")
    chip_ids = np.asarray(raw.id_list.astype(str), dtype="U8")
    if args.fine_tuned:
        with np.load(PRETRAINED / "labels.npz", allow_pickle=False) as saved:
            if not np.array_equal(saved["chip_ids"], chip_ids):
                raise ValueError("Training chip order differs from the pretrained visualization")
            selected = saved["selected_indices"].copy()
            labels = saved["means"].copy()
        if len(selected) != args.points:
            raise ValueError("Fine-tuned and pretrained figures must use the same sample size")
    else:
        selected = sample_indices(len(raw), args.points, args.seed)
        labels = []
        for i, chip in enumerate(raw.id_list, 1):
            with rasterio.open(Path(raw.dir_labels) / f"{chip}_agbm.tif") as source:
                y = source.read(1, masked=True)
                if np.ma.getmaskarray(y).any() or not np.isfinite(y.data).all():
                    raise ValueError(f"Invalid target for {chip}")
                labels.append(float(y.data.mean(dtype=np.float64)))
            if i % 1000 == 0 or i == len(raw):
                print(f"Biomass summaries: {i}/{len(raw)} chips", flush=True)
        labels = np.asarray(labels, np.float32)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "labels.npz", chip_ids=chip_ids, means=labels, selected_indices=selected)
    print(f"Random sample: {len(selected)} / {len(raw)} training chips", flush=True)
    for name in ("ssl4eo", "dofa", "terramind"):
        free, _ = torch.cuda.mem_get_info()
        if free < 8 * 1024**3:
            raise RuntimeError("Less than 8 GiB GPU memory free; stopping to protect existing training")
        encoder_name, _, _, bands = SPECS[name]
        cfg = OmegaConf.load(PANGAEA / "configs/encoder" / (encoder_name + ".yaml"))
        cfg.input_bands = {"optical": bands}
        local_dataset_cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
        local_dataset_cfg.root_path = str(DATA); local_dataset_cfg.multi_temporal, local_dataset_cfg.temp = 1, 6
        local_dataset_cfg.data_mean.optical, local_dataset_cfg.data_std.optical = stats["mean"], stats["std"]
        dataset = instantiate(local_dataset_cfg, split="train")
        pre_cfg = OmegaConf.load(PANGAEA / "configs/preprocessing/cls_resize.yaml")
        preprocess = instantiate(pre_cfg.val, dataset_cfg=local_dataset_cfg, encoder_cfg=cfg, _recursive_=False)
        model = instantiate(cfg)
        if args.fine_tuned:
            checkpoints = list((BASELINE_RUNS / name).rglob("checkpoint__best.pth"))
            if len(checkpoints) != 1:
                raise ValueError(f"Expected exactly one completed {name} best checkpoint")
            checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
            model.load_state_dict(encoder_state(checkpoint), strict=True)
            print(f"{name}: loaded fine-tuned encoder from {checkpoints[0]} (epoch {checkpoint['epoch']})", flush=True)
            del checkpoint
        else:
            model.load_encoder_weights(logging.getLogger(name))
        model = model.cuda().eval()
        loader = DataLoader(Sample(dataset, preprocess, selected), batch_size=args.batch_size, num_workers=2, pin_memory=True)
        all_features = []
        started = time.monotonic()
        with torch.inference_mode():
            for i, images in enumerate(loader, 1):
                features = pooled_features(model, images.cuda(non_blocking=True))
                if not torch.isfinite(features).all():
                    raise ValueError(f"Non-finite {name} features")
                all_features.append(features.cpu().numpy())
                if i % 20 == 0 or i == len(loader):
                    print(f"{name}: {min(i*args.batch_size,len(selected))}/{len(selected)} chips", flush=True)
        features = np.concatenate(all_features)
        np.savez_compressed(output / f"{name}_features.npz", features=features)
        print(f"{name}: extracted {features.shape} in {time.monotonic()-started:.1f}s", flush=True)
        del model, loader, all_features
        torch.cuda.empty_cache()
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1, 1, 1]})
    axes[0].hist(labels, bins=40, color="#7589a6", edgecolor="white", linewidth=0.3)
    axes[0].set(xlabel="Mean reference biomass per chip (Mg/ha)", ylabel="Training chips", title="Training biomass distribution")
    upper = float(np.quantile(labels, 0.99))
    if upper <= 0:
        raise ValueError("Unexpected biomass distribution")
    order = np.random.default_rng(args.seed).permutation(len(selected))
    for ax, name, title in zip(axes[1:], ("ssl4eo", "dofa", "terramind"), ("SSL4EO", "DOFA", "TerraMind")):
        with np.load(output / f"{name}_features.npz") as saved:
            features = saved["features"]
        print(f"Computing {name} UMAP", flush=True)
        projection = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=args.seed, n_jobs=1).fit_transform(features)
        np.save(output / f"{name}_umap.npy", projection)
        sc = ax.scatter(projection[order, 0], projection[order, 1], c=labels[selected][order], cmap="viridis",
                        vmin=0, vmax=upper, s=8, alpha=0.8, linewidths=0, rasterized=True)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.colorbar(sc, ax=axes[1:], label="Mean reference biomass (Mg/ha)", extend="max", shrink=0.82)
    stage = "fine-tuned" if args.fine_tuned else "pretrained"
    fig.suptitle(f"BioMassters: {stage} feature spaces", fontsize=15, fontweight="bold")
    fig.text(0.5, -0.02, f"March Sentinel-2 · {len(raw):,} training chips (histogram) · {len(selected):,} shared sampled chips (UMAP) · color capped at training 99th percentile ({upper:.1f} Mg/ha)", ha="center", fontsize=8)
    stem = "biomassters_finetuned_umap" if args.fine_tuned else "biomassters_pretrained_umap"
    fig.savefig(output / f"{stem}.png", dpi=250, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    print(f"Saved figures in {output}", flush=True)


if __name__ == "__main__":
    main()
