"""Rerun TerraMind-dependent feature analyses, reusing unchanged reference features."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from run_biomassters_matched_batch4_dag import DEFAULT_ROOT, PROJECT, PANGAEA, SCRIPT_DIR

LEGACY_AREA = PROJECT / "data/biomassters_area_features_01"
LEGACY_PRE = PROJECT / "data/biomassters_embedding_visualization_01"
LEGACY_FT = PROJECT / "data/biomassters_embedding_finetuned_01"


def terra_checkpoint(run_root, mode, subset):
    directory = run_root / mode / subset / "terramind"
    found = list(directory.rglob("checkpoint__best.pth"))
    if len(found) != 1:
        raise ValueError(f"Expected one TerraMind checkpoint in {directory}")
    return found[0]


def make_encoder(model_name, checkpoint_path):
    import logging
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from plot_biomassters_embeddings import encoder_state
    from smoke_biomassters_teachers import SPECS, encoder_config_path

    name, _, _, bands = SPECS[model_name]
    cfg = OmegaConf.load(encoder_config_path(name))
    cfg.input_bands = {"optical": bands}
    weights = Path(cfg.encoder_weights)
    cfg.encoder_weights = str(weights if weights.is_absolute() else (PANGAEA / weights).resolve())
    model = instantiate(cfg)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(encoder_state(saved), strict=True)
    epoch = int(saved["epoch"])
    return model, bands, int(cfg.input_size), epoch


def run_area(run_root):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader

    source = run_root / "evaluations" / "special" / "area_source"
    plots = run_root / "evaluations" / "special" / "area_plots"
    if source.exists() or plots.exists():
        raise FileExistsError("Area feature destination already exists")
    checkpoint = terra_checkpoint(run_root, "march", "original")
    data_root = PROJECT / "data/biomassters_paper_01"
    from extract_biomassters_area_features import GRID, PER_CHIP, SEED, Sample
    from plot_biomassters_embeddings import PANGAEA as PG

    stats = json.loads((data_root / "ready.json").read_text())["statistics"]
    data_cfg = OmegaConf.load(PG / "configs/dataset/biomassters.yaml")
    data_cfg.root_path = str(data_root); data_cfg.multi_temporal = 1; data_cfg.temp = 6
    data_cfg.data_mean.optical, data_cfg.data_std.optical = stats["mean"], stats["std"]
    raw = instantiate(data_cfg, split="val")
    source.mkdir(parents=True)
    for name in ("areas.npz", "terramind_pretrained.npz", "ssl4eo_pretrained.npz", "ssl4eo_finetuned.npz",
                 "dofa_pretrained.npz", "dofa_finetuned.npz"):
        shutil.copy2(LEGACY_AREA / name, source / name)
    with np.load(source / "areas.npz", allow_pickle=False) as saved:
        chip_ids, selected, positions = saved["chip_ids"], saved["validation_indices"], saved["positions"]
        count = len(saved["biomass"])
    if (not np.array_equal(chip_ids, np.asarray(raw.id_list.astype(str))[selected]) or len(selected) != 200
            or positions.shape != (200, PER_CHIP) or count != 200 * PER_CHIP):
        raise ValueError("Legacy area reference does not match current validation data")

    model, bands, input_size, epoch = make_encoder("terramind", checkpoint)
    ecfg = OmegaConf.load(PROJECT / "configs/encoder/terramind_large.yaml") if (PROJECT / "configs/encoder/terramind_large.yaml").is_file() else None
    if ecfg is None:
        from smoke_biomassters_teachers import encoder_config_path
        ecfg = OmegaConf.load(encoder_config_path("terramind_large"))
    pre_cfg = OmegaConf.load(PANGAEA / "configs/preprocessing/cls_resize.yaml")
    preprocess = instantiate(pre_cfg.val, dataset_cfg=data_cfg, encoder_cfg=ecfg, _recursive_=False)
    loader = DataLoader(Sample(raw, preprocess, selected), batch_size=4, num_workers=2, pin_memory=True)
    model = model.cuda().eval()
    outputs = []
    with torch.inference_mode():
        for images, batch_indices in loader:
            f = model({"optical": images.cuda(non_blocking=True)[:, :, 0]})[-1]
            if f.ndim != 4 or f.shape[-2:] != (GRID, GRID):
                raise ValueError(f"Unexpected TerraMind area feature shape: {tuple(f.shape)}")
            f = f.permute(0, 2, 3, 1).reshape(len(images), GRID * GRID, -1)
            indexes = torch.as_tensor(positions[batch_indices.numpy()], device=f.device)
            f = f.gather(1, indexes[..., None].expand(-1, -1, f.shape[-1]))
            if not torch.isfinite(f).all() or torch.any(torch.linalg.vector_norm(f, dim=-1) == 0):
                raise ValueError("Invalid TerraMind area features")
            outputs.append(F.normalize(f.float(), dim=-1).cpu().numpy())
    features = np.concatenate(outputs).reshape(count, -1)
    np.savez_compressed(source / "terramind_finetuned.npz", features=features)
    (source / "metadata.json").write_text(json.dumps({
        "split": "validation", "chips": 200, "areas_per_chip": PER_CHIP, "seed": SEED,
        "feature_grid": [GRID, GRID], "encoder_input": [224, 224], "reference_shape": [256, 256],
        "terramind_checkpoint": str(checkpoint.resolve()), "terramind_checkpoint_epoch": epoch,
        "unchanged_reference_arrays_copied_from": str(LEGACY_AREA),
        "note": "Only TerraMind fine-tuned features recomputed; areas, NDVI, pretrained and SSL4EO/DOFA arrays are unchanged."
    }, indent=2) + "\n")
    from plot_biomassters_area_features import main as plot_area
    sys.argv = ["plot_biomassters_area_features.py", "--source", str(source), "--output", str(plots)]
    plot_area()


def run_umap(run_root):
    import numpy as np
    import torch
    import umap
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plot_biomassters_embeddings import DATA, PANGAEA as PG, Sample, pooled_features
    from smoke_biomassters_teachers import encoder_config_path

    output = run_root / "evaluations" / "special" / "finetuned_umap"
    if output.exists():
        raise FileExistsError(output)
    checkpoint = terra_checkpoint(run_root, "march", "original")
    with np.load(LEGACY_PRE / "labels.npz", allow_pickle=False) as saved:
        chip_ids, selected, labels = saved["chip_ids"].copy(), saved["selected_indices"].copy(), saved["means"].copy()
    stats = json.loads((DATA / "ready.json").read_text())["statistics"]
    dataset_cfg = OmegaConf.load(PG / "configs/dataset/biomassters.yaml")
    dataset_cfg.root_path = str(DATA); dataset_cfg.multi_temporal, dataset_cfg.temp = 1, 6
    dataset_cfg.data_mean.optical, dataset_cfg.data_std.optical = stats["mean"], stats["std"]
    dataset = instantiate(dataset_cfg, split="train")
    if not np.array_equal(np.asarray(dataset.id_list.astype(str)), chip_ids):
        raise ValueError("Training chip order differs from legacy feature sample")
    model, bands, input_size, epoch = make_encoder("terramind", checkpoint)
    pre_cfg = OmegaConf.load(PG / "configs/preprocessing/cls_resize.yaml")
    ecfg = OmegaConf.load(encoder_config_path("terramind_large"))
    preprocess = instantiate(pre_cfg.val, dataset_cfg=dataset_cfg, encoder_cfg=ecfg, _recursive_=False)
    model = model.cuda().eval()
    loader = DataLoader(Sample(dataset, preprocess, selected), batch_size=4, num_workers=2, pin_memory=True)
    all_features = []
    with torch.inference_mode():
        for images in loader:
            features = pooled_features(model, images.cuda(non_blocking=True))
            if not torch.isfinite(features).all():
                raise ValueError("Non-finite TerraMind pooled features")
            all_features.append(features.cpu().numpy())
    output.mkdir(parents=True)
    features = np.concatenate(all_features)
    np.savez_compressed(output / "labels.npz", chip_ids=chip_ids, means=labels, selected_indices=selected)
    np.savez_compressed(output / "terramind_features.npz", features=features)
    for name in ("ssl4eo", "dofa"):
        shutil.copy2(LEGACY_FT / f"{name}_features.npz", output / f"{name}_features.npz")

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1, 1, 1]})
    axes[0].hist(labels, bins=40, color="#7589a6", edgecolor="white", linewidth=0.3)
    axes[0].set(xlabel="Mean reference biomass per chip (Mg/ha)", ylabel="Training chips", title="Training biomass distribution")
    upper = float(np.quantile(labels, 0.99))
    order = np.random.default_rng(234).permutation(len(selected))
    for ax, name, title in zip(axes[1:], ("ssl4eo", "dofa", "terramind"), ("SSL4EO", "DOFA", "TerraMind")):
        with np.load(output / f"{name}_features.npz") as saved:
            matrix = saved["features"]
        projection = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=234, n_jobs=1).fit_transform(matrix)
        np.save(output / f"{name}_umap.npy", projection)
        sc = ax.scatter(projection[order, 0], projection[order, 1], c=labels[selected][order], cmap="viridis",
                        vmin=0, vmax=upper, s=8, alpha=0.8, linewidths=0, rasterized=True)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.colorbar(sc, ax=axes[1:], label="Mean reference biomass (Mg/ha)", extend="max", shrink=0.82)
    fig.suptitle("BioMassters: fine-tuned feature spaces", fontsize=15, fontweight="bold")
    fig.text(0.5, -0.02, f"March Sentinel-2 · {len(dataset.id_list):,} training chips (histogram) · {len(selected):,} shared sampled chips (UMAP) · color capped at training 99th percentile ({upper:.1f} Mg/ha)", ha="center", fontsize=8)
    fig.savefig(output / "biomassters_finetuned_umap.png", dpi=250, bbox_inches="tight")
    fig.savefig(output / "biomassters_finetuned_umap.pdf", bbox_inches="tight")
    plt.close(fig)
    (output / "metadata.json").write_text(json.dumps({
        "seed": 234, "points": len(selected), "terramind_checkpoint": str(checkpoint.resolve()),
        "terramind_checkpoint_epoch": epoch, "unchanged_ssl4eo_dofa_features_from": str(LEGACY_FT),
        "selected_indices_sha256": __import__("hashlib").sha256(selected.tobytes()).hexdigest()
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("area", "umap"))
    parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    (run_area if args.task == "area" else run_umap)(args.run_root)
