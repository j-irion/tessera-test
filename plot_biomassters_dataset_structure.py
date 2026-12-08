"""Training-only continuous BioMassters dataset structure figures; CPU-only."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import tifffile

ROOT = Path.home() / "tessera-test/data"
DATA = ROOT / "biomassters_paper_01"
OUTPUT = ROOT / "biomassters_dataset_structure_02"
LAGS = np.array([1, 2, 4, 8, 16, 32, 64, 128])


def semivariances(image, lags, rng, samples_per_direction=128):
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2D reference biomass map")
    h, w = image.shape
    result = []
    for lag in lags:
        if lag < 1 or lag >= min(h, w):
            raise ValueError("Spatial lag is outside the chip")
        row = rng.integers(0, h, samples_per_direction)
        col = rng.integers(0, w - lag, samples_per_direction)
        horizontal = image[row, col].astype(np.float64) - image[row, col + lag]
        row = rng.integers(0, h - lag, samples_per_direction)
        col = rng.integers(0, w, samples_per_direction)
        vertical = image[row, col].astype(np.float64) - image[row + lag, col]
        result.append(float((np.square(horizontal).mean() + np.square(vertical).mean()) / 4))
    return np.asarray(result)


def ecdf_curve(values, max_points=5000):
    values = np.sort(np.asarray(values))
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("CDF requires non-empty finite observations")
    indices = np.unique(np.linspace(0, len(values)-1, min(len(values), max_points), dtype=int))
    return values[indices], (indices+1) / len(values)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}", flush=True)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not (DATA / "ready.json").is_file():
        raise FileNotFoundError("Prepared single-month BioMassters data is missing")
    with (DATA / "train_Data_list.csv").open(newline="") as f:
        chips = [row["chip_id"] for row in csv.DictReader(f)]
    if len(chips) < 256 or len(set(chips)) != len(chips):
        raise ValueError("Training chip list is incomplete or contains duplicates")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(234)
    spatial_indices = set(rng.choice(len(chips), 256, replace=False).tolist())
    means = np.empty(len(chips), np.float32); stds = np.empty(len(chips), np.float32)
    samples = np.empty((len(chips), 256), np.float32); semivariogram = []
    for i, chip in enumerate(chips):
        with rasterio.open(DATA / "train_agbm" / f"{chip}_agbm.tif") as source:
            y = source.read(1, masked=True)
            if y.shape != (256, 256) or np.ma.getmaskarray(y).any() or not np.isfinite(y.data).all():
                raise ValueError(f"Invalid biomass target: {chip}")
            y = y.data
        means[i] = y.mean(dtype=np.float64); stds[i] = y.std(dtype=np.float64)
        samples[i] = y.ravel()[rng.integers(0, y.size, size=256)]
        if i in spatial_indices:
            semivariogram.append(semivariances(y, LAGS, rng))
        if (i+1) % 500 == 0 or i+1 == len(chips):
            print(f"Read training biomass maps: {i+1}/{len(chips)}", flush=True)
    values = samples.ravel()
    semivariogram = np.stack(semivariogram)
    if len(semivariogram) != 256:
        raise ValueError("Spatial sample count mismatch")
    np.savez_compressed(OUTPUT / "statistics.npz", chip_ids=np.asarray(chips, dtype="U8"), means=means, stds=stds,
                        pixel_samples=values, spatial_semivariance=semivariogram, lags_pixels=LAGS)

    fig, ax = plt.subplots(figsize=(7.1, 5), layout="constrained")
    ax.scatter(means, stds, color="#397a9f", s=8, alpha=.24, linewidths=0, rasterized=True)
    ax.set(xlabel="Mean reference biomass per chip (Mg/ha)", ylabel="Within-chip biomass standard deviation (Mg/ha)",
           title="Biomass level and variation within each chip")
    fig.text(.5, -.02, f"Each point is one of {len(chips):,} training chips · full 256×256 reference map", ha="center", fontsize=9)
    save(fig, "biomassters_chip_mean_variation")

    fig, ax = plt.subplots(figsize=(7.1, 5), layout="constrained")
    for arr, label, color in [(values, "Reference pixels (sampled)", "#397a9f"),
                              (means, "Mean biomass per chip", "#e68b36")]:
        x, y = ecdf_curve(arr); ax.plot(x, y*100, label=label, color=color, linewidth=2)
    xmax = float(np.quantile(values, .999))
    ax.set(xlabel="Reference biomass (Mg/ha)", ylabel="Observations at or below value (%)",
           title="Continuous distribution of biomass", xlim=(0, xmax), ylim=(0, 100))
    ax.legend(frameon=False)
    fig.text(.5, -.02, f"{len(chips):,} training chips · 256 random pixels per chip · x-axis ends at sampled pixel 99.9th percentile ({xmax:.0f} Mg/ha)", ha="center", fontsize=8)
    save(fig, "biomassters_biomass_cdf")

    fig, ax = plt.subplots(figsize=(7.1, 5), layout="constrained")
    mean_sv = semivariogram.mean(axis=0)
    ax.plot(LAGS*10, mean_sv, marker="o", color="#4b9672", linewidth=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(LAGS*10, [str(int(d)) for d in LAGS*10])
    ax.set(xlabel="Within-chip separation (m)", ylabel="Semivariance ((Mg/ha)²)",
           title="How does biomass vary over distance?")
    fig.text(.5, -.02, "256 randomly selected training chips · 256 pixel pairs per chip and distance · horizontal/vertical", ha="center", fontsize=9)
    save(fig, "biomassters_spatial_semivariogram")

    ranks = [0.10, 0.35, 0.65, 0.90]
    ordered = np.argsort(means)
    selected = [int(ordered[round(q*(len(chips)-1))]) for q in ranks]
    vmax = float(np.quantile(values, .99))
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    for col, (idx, quantile) in enumerate(zip(selected, ranks)):
        chip = chips[idx]
        optical = tifffile.imread(DATA / "train_features" / f"{chip}_S2_06.tif")
        if optical.shape != (256, 256, 11):
            raise ValueError(f"Unexpected Sentinel-2 shape for {chip}")
        rgb = optical[:, :, [2, 1, 0]].astype(np.float32)
        low, high = np.percentile(rgb, [2, 98])
        rgb = np.clip((rgb-low)/max(float(high-low), 1e-6), 0, 1)
        with rasterio.open(DATA / "train_agbm" / f"{chip}_agbm.tif") as source:
            y = source.read(1)
        axes[0, col].imshow(rgb); im = axes[1, col].imshow(y, cmap="viridis", vmin=0, vmax=vmax)
        axes[0, col].set_title(f"{int(quantile*100)}th percentile\nmean: {means[idx]:.1f} Mg/ha", fontsize=10)
        for row in range(2): axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
    axes[0, 0].set_ylabel("March Sentinel-2 RGB")
    axes[1, 0].set_ylabel("Reference biomass")
    fig.colorbar(im, ax=axes[1, :], label="Reference biomass (Mg/ha)", extend="max", shrink=.85)
    fig.suptitle("BioMassters examples: imagery and biomass maps", fontsize=14, fontweight="bold")
    fig.text(.5, -.02, "Training chips selected by rank of mean biomass, not classes · RGB contrast stretched separately · biomass colors capped at sampled 99th percentile", ha="center", fontsize=8)
    save(fig, "biomassters_image_biomass_examples")
    (OUTPUT / "metadata.json").write_text(json.dumps({"training_chips": len(chips), "seed": 234,
                                                       "pixels_sampled_per_chip": 256, "spatial_chips": 256,
                                                       "pixel_pairs_per_chip_and_lag": 256,
                                                       "example_chips": [chips[i] for i in selected]}, indent=2) + "\n")
    print(f"Saved all dataset figures in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
