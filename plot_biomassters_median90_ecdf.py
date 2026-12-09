"""Compare exact training-pixel biomass ECDFs before/after median-90 selection."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from analyze_biomassters_median_subsets import DATA, summarize_map

ROOT = Path.home() / "tessera-test"
SUBSET = ROOT / "data/biomassters_median90_train_01/subset_manifest.json"
OUTPUT = ROOT / "data/biomassters_median90_ecdf_01"


def ecdf_at(sorted_values, points):
    if sorted_values.ndim != 1 or not len(sorted_values):
        raise ValueError("Expected a non-empty sorted vector")
    return np.searchsorted(sorted_values, points, side="right") / len(sorted_values)


def save_figure(x, full_cdf, subset_cdf, metadata, output):
    xmax = metadata["xmax"]
    fig, ax = plt.subplots(figsize=(7.6, 5), layout="constrained")
    ax.plot(x, full_cdf*100, color="#397a9f", linewidth=2.4, label=f"All training chips (n={metadata['full_chips']:,})")
    ax.plot(x, subset_cdf*100, color="#e28a39", linewidth=2.4, label=f"Median >90 subset (n={metadata['subset_chips']:,})")
    ax.set(title="How does the median >90 selection change biomass?", xlabel="Reference biomass per pixel (Mg/ha)",
           ylabel="Pixels at or below biomass (%)", xlim=(0, xmax), ylim=(0, 100))
    ax.grid(alpha=.18); ax.legend(frameon=False, loc="lower right")
    fig.text(.5, -.09, f"Every training reference pixel · subset is part of the full training set\nX-axis ends at the larger of the two 99.9th percentiles ({xmax:.1f} Mg/ha)", ha="center", fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"biomassters_median90_pixel_ecdf.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    with (DATA / "train_Data_list.csv").open(newline="") as f:
        chips = [r["chip_id"] for r in csv.DictReader(f)]
    manifest = json.loads(SUBSET.read_text())
    if manifest["selection"]["threshold_mg_ha"] != 90 or manifest["selection"]["comparison"] != "strictly_greater_than":
        raise ValueError("Unexpected subset rule")
    chosen = manifest["training_chip_ids"]; selected = set(chosen)
    if len(chips) != 6531 or len(chips) != len(set(chips)) or len(chosen) != 668 or len(selected) != len(chosen) or not selected <= set(chips):
        raise ValueError("Unexpected training IDs or subset")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    full = np.empty(len(chips)*256*256, np.float32)
    subset = np.empty(len(chosen)*256*256, np.float32)
    counts = np.zeros(4, np.int64); subset_counts = np.zeros(4, np.int64); j = 0
    for i, chip in enumerate(chips):
        with rasterio.open(DATA / "train_agbm" / f"{chip}_agbm.tif") as source:
            y = source.read(1, masked=True)
            if y.shape != (256, 256) or y.dtype != np.float32 or np.ma.getmaskarray(y).any():
                raise ValueError(f"Invalid reference target: {chip}")
            median, bins = summarize_map(y.data)
            if (median > 90) != (chip in selected):
                raise ValueError(f"Saved selection does not match reference median: {chip}")
            full[i*65536:(i+1)*65536] = y.data.ravel(); counts += bins
            if chip in selected:
                subset[j*65536:(j+1)*65536] = y.data.ravel(); subset_counts += bins; j += 1
        if (i+1) % 500 == 0 or i+1 == len(chips):
            print(f"Read training reference maps: {i+1}/{len(chips)}", flush=True)
    expected = json.loads((ROOT / "results/biomassters_median_selection_01/results.json").read_text())
    if counts.tolist() != expected["source_splits"]["train"]["pixel_counts"] or j != len(chosen):
        raise ValueError("Pixel counts or selected chip count mismatch")
    print("Sorting all reference pixels", flush=True)
    full.sort(); subset.sort()
    xmax = max(float(full[int((len(full)-1)*.999)]), float(subset[int((len(subset)-1)*.999)]))
    if not np.isfinite(xmax) or xmax <= 0: raise ValueError("Invalid plotting range")
    x = np.linspace(0, xmax, 5000)
    full_cdf = ecdf_at(full, x); subset_cdf = ecdf_at(subset, x)
    np.savez_compressed(OUTPUT / "ecdf.npz", biomass=x, full_cdf=full_cdf, subset_cdf=subset_cdf)
    result = {"full_chips": len(chips), "subset_chips": len(chosen), "full_pixels": len(full), "subset_pixels": len(subset),
              "full_pixel_counts": counts.tolist(), "subset_pixel_counts": subset_counts.tolist(), "xmax": xmax,
              "plot": "ECDF calculated from every reference pixel; x-axis ends at the larger of the two 99.9th percentiles"}
    with (OUTPUT / "metadata.json").open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    save_figure(x, full_cdf, subset_cdf, result, OUTPUT)
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
