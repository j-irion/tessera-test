"""Compare percentile-selected subsets with the median-90 pixel ECDF."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from analyze_biomassters_median_subsets import DATA
from plot_biomassters_median90_ecdf import ecdf_at

ROOT = Path.home() / "tessera-test"
PREVIOUS = ROOT / "data/biomassters_median90_ecdf_01"
PERCENTILES = ROOT / "results/biomassters_percentile_counts_01"
OUTPUT = ROOT / "data/biomassters_percentile90_ecdf_01"


def selected_ids(rows, percentile, threshold=90):
    column = f"p{percentile}_mg_ha"
    result = []
    for row in rows:
        value = float(row[column])
        if not np.isfinite(value):
            raise ValueError("Invalid reference percentile")
        if value > threshold:
            result.append(row["chip_id"])
    if len(result) != len(set(result)):
        raise ValueError("Duplicate chip IDs")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matched", action="store_true", help="Use p75 >145 and p95 >268")
    args = parser.parse_args()
    output = ROOT / "data/biomassters_percentile_matched_ecdf_01" if args.matched else OUTPUT
    thresholds = {50: 90, 75: 145 if args.matched else 90, 95: 268 if args.matched else 90}
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    split_path = DATA / "train_Data_list.csv"
    with split_path.open(newline="") as f:
        chips = [r["chip_id"] for r in csv.DictReader(f)]
    counts = json.loads((PERCENTILES / "counts.json").read_text())
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != counts["source_split_sha256"]["train"]:
        raise ValueError("Training split differs from the saved percentiles")
    with (PERCENTILES / "per_chip_percentiles.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    if [r["chip_id"] for r in rows] != chips or len(chips) != 6531:
        raise ValueError("Percentile chip order differs from the training split")
    selected = {q: set(selected_ids(rows, q, thresholds[q])) for q in (50, 75, 95)}
    manifest = json.loads((ROOT / "data/biomassters_median90_train_01/subset_manifest.json").read_text())
    if selected[50] != set(manifest["training_chip_ids"]):
        raise ValueError("Median-90 selection does not match the saved training subset")
    if not args.matched and not selected[50] <= selected[75] <= selected[95]:
        raise ValueError("Same-threshold percentile subsets must be nested")
    expected_sizes = [668, 670, 649] if args.matched else [668, 3872, 6174]
    if [len(selected[q]) for q in (50, 75, 95)] != expected_sizes:
        raise ValueError("Unexpected percentile subset sizes")
    prior = json.loads((PREVIOUS / "metadata.json").read_text())
    if prior["full_chips"] != len(chips) or prior["subset_chips"] != len(selected[50]):
        raise ValueError("Previous ECDF does not match the saved subsets")
    with np.load(PREVIOUS / "ecdf.npz", allow_pickle=False) as d:
        x, full_cdf, median_cdf = (d[k].copy() for k in ("biomass", "full_cdf", "subset_cdf"))
    output.mkdir(parents=True, exist_ok=False)
    pixels = {q: np.empty(len(selected[q])*256*256, np.float32) for q in (75, 95)}
    offsets = {75: 0, 95: 0}
    for i, chip in enumerate(chips, 1):
        if chip not in selected[75] and chip not in selected[95]:
            continue
        with rasterio.open(DATA / "train_agbm" / f"{chip}_agbm.tif") as source:
            y = source.read(1, masked=True)
            if y.shape != (256, 256) or y.dtype != np.float32 or np.ma.getmaskarray(y).any() or not np.isfinite(y.data).all() or np.any(y.data < 0):
                raise ValueError(f"Invalid reference target: {chip}")
            for q in (75, 95):
                if chip in selected[q]:
                    offset = offsets[q]; pixels[q][offset:offset+65536] = y.data.ravel(); offsets[q] += 65536
        if i % 500 == 0 or i == len(chips):
            print(f"Scanned training chips: {i}/{len(chips)}", flush=True)
    if any(offsets[q] != len(pixels[q]) for q in (75, 95)):
        raise ValueError("Pixel count does not match subset size")
    curves = {}; summary = {}
    for q in (75, 95):
        print(f"Sorting percentile-{q} reference pixels", flush=True)
        pixels[q].sort()
        curves[q] = ecdf_at(pixels[q], x)
        below100 = int(np.searchsorted(pixels[q], 100, side="left"))
        at_least300 = len(pixels[q]) - int(np.searchsorted(pixels[q], 300, side="left"))
        summary[str(q)] = {"chips": len(selected[q]), "pixels": len(pixels[q]),
                           "below_100_pixels": below100, "at_least_300_pixels": at_least300}
        del pixels[q]
    np.savez_compressed(output / "ecdf.npz", biomass=x, full_cdf=full_cdf, p50_cdf=median_cdf,
                        p75_cdf=curves[75], p95_cdf=curves[95])
    metadata = {"thresholds_mg_ha": thresholds, "comparison": "strictly_greater_than", "full_chips": len(chips),
                "p50_chips": len(selected[50]), "new_subsets": summary,
                "overlap_counts": {"p50_p75": len(selected[50] & selected[75]), "p50_p95": len(selected[50] & selected[95]),
                                   "p75_p95": len(selected[75] & selected[95])},
                "xmax": prior["xmax"], "plot": "Every training reference pixel; previous full and p50 curves reused on the same x grid"}
    with (output / "metadata.json").open("x") as f:
        json.dump(metadata, f, indent=2); f.write("\n")
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(x, full_cdf*100, color="#397a9f", linewidth=2.4, label=f"All training chips (n={len(chips):,})")
    ax.plot(x, median_cdf*100, color="#e28a39", linewidth=2.4, label=f"50th percentile >{thresholds[50]} (n={len(selected[50]):,})")
    ax.plot(x, curves[75]*100, color="#239276", linewidth=2.4, label=f"75th percentile >{thresholds[75]} (n={len(selected[75]):,})")
    ax.plot(x, curves[95]*100, color="#9b58a4", linewidth=2.4, linestyle="--", label=f"95th percentile >{thresholds[95]} (n={len(selected[95]):,})")
    ax.set(title="How percentile-based selection changes biomass", xlabel="Reference biomass per pixel (Mg/ha)",
           ylabel="Pixels at or below biomass (%)", xlim=(0, float(x[-1])), ylim=(0, 100))
    ax.grid(alpha=.18); ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.text(.5, -.09, f"Every training reference pixel · each subset is part of the full training set\nSame x-axis as the previous ECDF; values above {float(x[-1]):.1f} Mg/ha are outside the displayed range", ha="center", fontsize=8)
    stem = "biomassters_percentile_matched_pixel_ecdf" if args.matched else "biomassters_percentile90_pixel_ecdf"
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
