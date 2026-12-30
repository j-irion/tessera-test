"""Joint TerraMind UMAP of matched training and test chips across seasons."""
import argparse
import csv
import glob
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import umap
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

import biomassters_kd as kd
from plot_biomassters_embeddings import Sample, encoder_state, pooled_features
from plot_biomassters_setup import TRACKER, SEASONS, load_ids, monthly_counts
from smoke_biomassters_teachers import SPECS

ROOT = Path.home() / "tessera-test"
DATA = ROOT / "data/biomassters_year_seasons_01/teacher"
OUTPUT = ROOT / "data/biomassters_season_umap_01"
PANGAEA = Path.home() / "pangaea-bench"
SEED = 234
PER_SPLIT = 150
ORDER = ("winter", "spring", "summer", "autumn")


def choose_observations(ids, observed, count, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for split in ("train", "test"):
        months = {chip: [] for chip in ids[split]}
        for chip, month in observed[split]: months[chip].append(month)
        candidates = sorted(chip for chip, available in months.items()
                            if all(any(m in available for m in SEASONS[season]) for season in ORDER))
        if count > len(candidates) or count < 2: raise ValueError(f"Not enough common-season chips: {split}")
        chosen = sorted(rng.choice(candidates, size=count, replace=False).tolist())
        for chip in chosen:
            for season in ORDER:
                available = sorted(m for m in SEASONS[season] if m in months[chip])
                selected.append({"split": split, "chip_id": chip, "season": season, "month": int(rng.choice(available))})
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    torch.set_num_threads(6)
    ids = load_ids()
    with TRACKER.open(newline="") as f:
        _, _, observed = monthly_counts(csv.DictReader(f), ids)
    selected = choose_observations(ids, observed, PER_SPLIT, SEED)
    cfg = kd.configurations(); cfg._target_ = "biomassters_year_seasons.AnnualBioMassters"; cfg.root_path = str(DATA)
    stats = json.loads((DATA / "ready.json").read_text())["statistics"]
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    encoder_name, _, _, bands = SPECS["terramind"]
    enc_cfg = OmegaConf.load(PANGAEA / "configs/encoder" / (encoder_name + ".yaml")); enc_cfg.input_bands = {"optical": bands}
    preprocess = kd.preprocessor(cfg, bands)
    checkpoint = ([str(args.checkpoint.resolve())] if args.checkpoint is not None else
                  glob.glob(str(ROOT / "data/runs/biomassters_year_seasons_01/teacher/terramind/**/checkpoint__best.pth"), recursive=True))
    if len(checkpoint) != 1 or not Path(checkpoint[0]).is_file(): raise ValueError("Expected exactly one annual TerraMind checkpoint")
    model = instantiate(enc_cfg)
    state = torch.load(checkpoint[0], map_location="cpu", weights_only=False, mmap=True)
    epoch = int(state["epoch"]); model.load_state_dict(encoder_state(state), strict=True); del state
    model = model.cpu().eval()
    features = []
    for split in ("train", "test"):
        dataset = instantiate(cfg, split=split)
        chip_order = np.asarray(dataset.id_list.astype(str))
        index = {(chip_order[i], month): j for j, (i, month) in enumerate(dataset.observations)}
        rows = [r for r in selected if r["split"] == split]
        indices = [index[(r["chip_id"], r["month"])] for r in rows]
        loader = DataLoader(Sample(dataset, preprocess, indices), batch_size=2, num_workers=0)
        start = time.monotonic()
        with torch.inference_mode():
            for i, batch in enumerate(loader, 1):
                f = pooled_features(model, batch)
                if not torch.isfinite(f).all() or torch.any(torch.linalg.vector_norm(f, dim=-1) == 0):
                    raise ValueError("Invalid TerraMind features")
                features.append(f.numpy())
                if i % 25 == 0 or i == len(loader):
                    print(f"{split}: {min(2*i, len(rows))}/{len(rows)} observations in {time.monotonic()-start:.0f}s", flush=True)
    features = np.concatenate(features)
    if len(features) != len(selected): raise ValueError("Feature count mismatch")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "features.npz", features=features)
    (output / "observations.json").write_text(json.dumps(selected, indent=2) + "\n")
    print("Fitting one joint UMAP", flush=True)
    projection = umap.UMAP(n_neighbors=15, min_dist=.1, metric="cosine", random_state=SEED, n_jobs=1).fit_transform(features)
    np.save(output / "umap.npy", projection)
    summary = {"seed": SEED, "chips_per_split": PER_SPLIT, "observations": len(selected), "months_per_chip": "one random available image in each season",
        "split": ["train", "test"], "teacher_checkpoint": checkpoint[0], "teacher_epoch": epoch,
        "encoder_features": "spatial mean of final TerraMind encoder layer, L2 normalized", "fit": "one joint UMAP; cosine metric, n_neighbors=15, min_dist=0.1",
        "device": "CPU", "cloud_filter": "none", "month_counts": {s: {str(m): sum(r["season"] == s and r["month"] == m for r in selected) for m in SEASONS[s]} for s in ORDER}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    split = np.asarray([r["split"] for r in selected]); season = np.asarray([r["season"] for r in selected]); rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4), sharex=True, sharey=True, layout="constrained")
    overall = axes.flat[0]
    for s, color in zip(ORDER, ("#4c78a8", "#59a14f", "#e69f00", "#b565a7")):
        idx = rng.permutation(np.flatnonzero(season == s)); overall.scatter(*projection[idx].T, s=6, c=color, alpha=.65, linewidths=0, label=s.title(), rasterized=True)
    overall.set_title("All sampled seasons"); overall.legend(fontsize=7, loc="best")
    for ax, s in zip(axes.flat[1:5], ORDER):
        ax.scatter(*projection.T, s=3, c="#dedede", alpha=.3, linewidths=0, rasterized=True)
        for group, color in (("train", "#0072b2"), ("test", "#009e73")):
            idx = rng.permutation(np.flatnonzero((season == s) & (split == group)))
            ax.scatter(*projection[idx].T, s=9, c=color, alpha=.75, linewidths=0, label=group.title(), rasterized=True)
        ax.set_title(s.title()); ax.legend(fontsize=7, loc="best")
    axes.flat[5].axis("off")
    for ax in axes.flat[:5]:
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.savefig(output / "biomassters_season_terramind_umap.pdf"); plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__": main()
