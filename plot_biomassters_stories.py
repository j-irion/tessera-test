"""Visual examples and an explicitly exploratory BioMassters subset-selection pilot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import tifffile

from plot_biomassters_dataset_structure import ecdf_curve

ROOT = Path.home() / "tessera-test/data"
DATA = ROOT / "biomassters_paper_01"
MONTHLY = ROOT / "biomassters_timeseries_01/train_features"
SOURCE = ROOT / "biomassters_dataset_structure_02/statistics.npz"
EMBEDDINGS = ROOT / "biomassters_embedding_visualization_01"
OUTPUT = ROOT / "biomassters_story_figures_02"


def kcenter(features, count, start):
    if features.ndim != 2 or not (1 <= count <= len(features)) or not (0 <= start < len(features)):
        raise ValueError("Invalid features, subset size or starting chip")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(features).all() or np.any(norms == 0):
        raise ValueError("Invalid feature vectors")
    x = features / norms
    chosen = [start]
    nearest = np.maximum(0, 1 - x @ x[start])
    nearest[start] = -np.inf
    while len(chosen) < count:
        idx = int(np.argmax(nearest))
        chosen.append(idx)
        nearest = np.minimum(nearest, np.maximum(0, 1 - x @ x[idx]))
        nearest[chosen] = -np.inf
    return np.asarray(chosen)


def rgb_raw(path):
    x = tifffile.imread(path)
    if x.shape != (256, 256, 11) or not np.isfinite(x).all():
        raise ValueError(f"Invalid image {path}")
    return x[:, :, [2, 1, 0]].astype(np.float32)


def contrast(images):
    low, high = np.percentile(np.stack(images), [2, 98])
    return [np.clip((x-low)/max(float(high-low), 1e-6), 0, 1) for x in images]


def target(chip):
    with rasterio.open(DATA / "train_agbm" / f"{chip}_agbm.tif") as src:
        x = src.read(1, masked=True)
    if x.shape != (256, 256) or np.ma.getmaskarray(x).any() or not np.isfinite(x.data).all():
        raise ValueError(f"Invalid biomass target {chip}")
    return x.data


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}", flush=True)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    with np.load(SOURCE, allow_pickle=False) as d:
        ids, means, stds, pixel_samples = (d[k].copy() for k in ("chip_ids", "means", "stds", "pixel_samples"))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    median = float(np.median(means))
    eligible = np.flatnonzero(np.abs(means-median) <= 1)
    if len(eligible) < 2:
        raise ValueError("Too few chips close to the training median")
    pair = [int(eligible[np.argmin(stds[eligible])]), int(eligible[np.argmax(stds[eligible])])]
    vmax = float(np.quantile(pixel_samples, .99))
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.6), layout="constrained")
    rgbs = contrast([rgb_raw(DATA / "train_features" / f"{ids[i]}_S2_06.tif") for i in pair])
    for j, idx in enumerate(pair):
        axes[0, j].imshow(rgbs[j]); im = axes[1, j].imshow(target(ids[idx]), cmap="viridis", vmin=0, vmax=vmax)
        axes[0, j].set_title(f"Chip {ids[idx]}\nmean {means[idx]:.1f} · std {stds[idx]:.1f} Mg/ha", fontsize=10)
        for ax in axes[:, j]: ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("March Sentinel-2 RGB"); axes[1, 0].set_ylabel("Reference biomass")
    fig.colorbar(im, ax=axes[1, :], label="Reference biomass (Mg/ha)", extend="max", shrink=.85)
    fig.suptitle("Similar mean biomass, different spatial maps", fontsize=13, fontweight="bold")
    fig.text(.5, -.02, "Among training chips within 1 Mg/ha of the median mean, examples have smallest and largest within-chip standard deviation.\nShared RGB contrast; biomass color capped at training pixel 99th percentile.", ha="center", fontsize=8)
    save(fig, "biomassters_same_mean_different_maps")

    months = [(0, "September"), (3, "December"), (6, "March"), (9, "June")]
    available = [i for i in range(len(ids)) if all((MONTHLY / f"{ids[i]}_S2_{m:02d}.tif").is_file() for m, _ in months)]
    if not available:
        raise ValueError("No training chip has all four seasonal observations")
    idx = min(available, key=lambda i: (abs(float(means[i])-median), str(ids[i])))
    images = [contrast([rgb_raw(MONTHLY / f"{ids[idx]}_S2_{m:02d}.tif")])[0] for m, _ in months]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), layout="constrained")
    for ax, image, (_, month) in zip(axes, images, months):
        ax.imshow(image); ax.set_title(month); ax.set_xticks([]); ax.set_yticks([])
    im = axes[-1].imshow(target(ids[idx]), cmap="viridis", vmin=0, vmax=vmax)
    axes[-1].set_title("Reference biomass"); axes[-1].set_xticks([]); axes[-1].set_yticks([])
    fig.colorbar(im, ax=axes[-1], label="Mg/ha", extend="max", shrink=.78)
    fig.suptitle(f"One location across the seasons · chip {ids[idx]}", fontsize=13, fontweight="bold")
    fig.text(.5, -.02, "Training chip closest to the median mean with all four months available · RGB contrast adjusted separately (brightness not comparable)\nBiomass color capped at training pixel 99th percentile", ha="center", fontsize=8)
    save(fig, "biomassters_one_location_seasons")

    with np.load(EMBEDDINGS / "labels.npz", allow_pickle=False) as d:
        label = d["means"][d["selected_indices"]]
    with np.load(EMBEDDINGS / "ssl4eo_features.npz", allow_pickle=False) as d:
        x = d["features"].copy()
    if len(x) != len(label) or len(x) != 1000:
        raise ValueError("Expected the same 1,000 training chips used by the embedding figure")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    rng = np.random.default_rng(234)
    random = rng.choice(len(x), 100, replace=False)
    chosen = kcenter(x, 100, int(random[0]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for subset, title, color in [(np.arange(len(x)), "All 1,000", "#333333"), (random, "Random 100", "#d1812f"),
                                 (chosen, "Farthest-first 100", "#318a82")]:
        a, b = ecdf_curve(label[subset]); axes[0].plot(a, b*100, label=title, color=color, linewidth=2)
    for subset, title, color in [(random, "Random 100", "#d1812f"), (chosen, "Farthest-first 100", "#318a82")]:
        distances = np.maximum(0, 1 - np.max(x @ x[subset].T, axis=1))
        a, b = ecdf_curve(distances); axes[1].plot(a, b*100, label=title, color=color, linewidth=2)
    axes[0].set(xlabel="Mean reference biomass per chip (Mg/ha)", ylabel="Chips at or below value (%)", title="Biomass values represented")
    axes[1].set(xlabel="Cosine distance to nearest selected chip", ylabel="Candidate chips at or below distance (%)", title="Feature-space coverage")
    for ax in axes: ax.legend(frameon=False, fontsize=9); ax.set_ylim(0, 100)
    fig.suptitle("Illustrative subset selection on pretrained SSL4EO features", fontsize=13, fontweight="bold")
    fig.text(.5, -.04, "Training-only pilot: 100 of the same 1,000 sampled chips · one random draw · selected chips included in coverage\nFarthest-first uses features only; biomass labels are shown afterwards. No student training or performance comparison.", ha="center", fontsize=8)
    save(fig, "biomassters_coreset_coverage_pilot")
    (OUTPUT / "metadata.json").write_text(json.dumps({"pair_chips": [str(ids[i]) for i in pair], "training_median_mean": median,
                    "seasonal_chip": str(ids[idx]), "subset_seed": 234, "subset_budget": 100,
                    "random_indices": random.tolist(), "farthest_first_indices": chosen.tolist()}, indent=2) + "\n")
    print(f"Saved figures in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
