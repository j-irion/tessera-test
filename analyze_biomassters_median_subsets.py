"""Describe March reference-map median subsets without modifying the data splits."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path.home() / "tessera-test"
DATA = ROOT / "data/biomassters_paper_01"
OUTPUT = ROOT / "data/biomassters_median_selection_01"
SPLITS = ("train", "val", "test")
THRESHOLDS = (150, 200)
LABELS = ("0_to_below_100", "100_to_below_200", "200_to_below_300", "300_plus")


def summarize_map(array):
    if array.ndim != 2 or not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError("Reference map must be finite, nonnegative and two-dimensional")
    cumulative = [int(np.count_nonzero(array < x)) for x in (100, 200, 300)]
    counts = [cumulative[0], cumulative[1] - cumulative[0], cumulative[2] - cumulative[1], array.size - cumulative[2]]
    return float(np.median(array.astype(np.float64))), counts


def read_splits():
    ready = json.loads((DATA / "ready.json").read_text())
    if ready["month"] != 6:
        raise ValueError("Expected the March dataset")
    splits = {}; all_ids = set()
    for split in SPLITS:
        with (DATA / f"{split}_Data_list.csv").open(newline="") as f:
            ids = [row["chip_id"] for row in csv.DictReader(f)]
        if len(ids) != ready["splits"][split] or len(ids) != len(set(ids)) or all_ids.intersection(ids):
            raise ValueError(f"Invalid or overlapping split: {split}")
        splits[split] = ids; all_ids.update(ids)
    return splits


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    splits = read_splits()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    source = {}; selected = {str(t): {s: {"chip_ids": [], "medians": [], "pixel_counts": [0]*4} for s in SPLITS} for t in THRESHOLDS}
    for split, chips in splits.items():
        source[split] = {"chips": len(chips), "pixel_counts": [0]*4,
                         "manifest_sha256": hashlib.sha256((DATA / f"{split}_Data_list.csv").read_bytes()).hexdigest()}
        target_dir = DATA / ("test_agbm" if split == "test" else "train_agbm")
        for i, chip in enumerate(chips, 1):
            with rasterio.open(target_dir / f"{chip}_agbm.tif") as src:
                image = src.read(1, masked=True)
                if image.shape != (256, 256) or np.ma.getmaskarray(image).any():
                    raise ValueError(f"Invalid biomass reference map: {split}/{chip}")
                median, counts = summarize_map(image.data)
            source[split]["pixel_counts"] = [a+b for a, b in zip(source[split]["pixel_counts"], counts)]
            for threshold in THRESHOLDS:
                if median > threshold:
                    group = selected[str(threshold)][split]
                    group["chip_ids"].append(chip); group["medians"].append(median)
                    group["pixel_counts"] = [a+b for a, b in zip(group["pixel_counts"], counts)]
            if i % 500 == 0 or i == len(chips):
                print(f"{split}: {i}/{len(chips)} reference maps", flush=True)
    if not set(selected["200"]["train"]["chip_ids"]) <= set(selected["150"]["train"]["chip_ids"]):
        raise ValueError("Median threshold subsets are inconsistent")
    for split in SPLITS:
        if sum(source[split]["pixel_counts"]) != len(splits[split]) * 256*256:
            raise ValueError("Full distribution does not match pixel count")
        if not set(selected["200"][split]["chip_ids"]) <= set(selected["150"][split]["chip_ids"]):
            raise ValueError(f"Threshold subsets are inconsistent: {split}")
        for threshold in THRESHOLDS:
            group = selected[str(threshold)][split]
            if sum(group["pixel_counts"]) != len(group["chip_ids"]) * 256*256:
                raise ValueError("Selected distribution does not match pixel count")
    prior = json.loads((ROOT / "results/biomassters_bin_rmse_01/four_bins.json").read_text())
    if source["test"]["pixel_counts"] != prior["counts"]:
        raise ValueError("Test pixel distribution differs from previous evaluation")
    result = {"source": str(DATA), "description": "median of all 256x256 reference pixels; strictly greater than threshold",
              "bin_labels": list(LABELS), "thresholds_mg_ha": list(THRESHOLDS), "source_splits": source, "selected": selected}
    with (OUTPUT / "results.json").open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    for threshold in THRESHOLDS:
        groups = selected[str(threshold)]
        print(f"Median >{threshold}: " + ", ".join(f"{s}={len(groups[s]['chip_ids'])}" for s in SPLITS), flush=True)
    print(f"Saved {OUTPUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
