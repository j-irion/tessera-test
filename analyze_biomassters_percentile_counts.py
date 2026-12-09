"""Count March chips above reference-pixel percentile thresholds."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio

from analyze_biomassters_median_subsets import DATA, read_splits

ROOT = Path.home() / "tessera-test"
OUTPUT = ROOT / "data/biomassters_percentile_counts_01"
THRESHOLDS = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 225, 250, 275, 300, 350, 400, 500)
PERCENTILES = (50, 75, 95)


def pixel_percentiles(image):
    if image.ndim != 2 or not np.isfinite(image).all() or np.any(image < 0):
        raise ValueError("Reference biomass map must be finite, nonnegative and two-dimensional")
    return np.percentile(image.astype(np.float64), PERCENTILES, method="linear")


def threshold_counts(values, thresholds):
    values = np.asarray(values)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite one-dimensional percentile values")
    return [int(np.count_nonzero(values > threshold)) for threshold in thresholds]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    splits = read_splits(); OUTPUT.mkdir(parents=True, exist_ok=False)
    values = {}; rows = []
    for split, chips in splits.items():
        folder = DATA / ("test_agbm" if split == "test" else "train_agbm")
        percentiles = []
        for i, chip in enumerate(chips, 1):
            with rasterio.open(folder / f"{chip}_agbm.tif") as source:
                image = source.read(1, masked=True)
                if image.shape != (256, 256) or np.ma.getmaskarray(image).any():
                    raise ValueError(f"Invalid reference map: {split}/{chip}")
                values_for_chip = pixel_percentiles(image.data)
            percentiles.append(values_for_chip)
            rows.append([split, chip, *(float(x) for x in values_for_chip)])
            if i % 500 == 0 or i == len(chips):
                print(f"{split}: {i}/{len(chips)} reference maps", flush=True)
        values[split] = np.asarray(percentiles)
    if sum(len(x) for x in values.values()) != 10944:
        raise ValueError("Unexpected March dataset size")
    selected90 = {chip for i, chip in enumerate(splits["train"]) if values["train"][i, 0] > 90}
    manifest = json.loads((ROOT / "data/biomassters_median90_train_01/subset_manifest.json").read_text())
    if selected90 != set(manifest["training_chip_ids"]):
        raise ValueError("Computed medians differ from the saved median-90 training subset")
    with (OUTPUT / "per_chip_percentiles.csv").open("x", newline="") as f:
        w = csv.writer(f); w.writerow(["split", "chip_id", "p50_mg_ha", "p75_mg_ha", "p95_mg_ha"]); w.writerows(rows)
    groups = {**values, "all_march": np.concatenate([values[s] for s in ("train", "val", "test")])}
    counts = {scope: {str(p): threshold_counts(array[:, i], THRESHOLDS) for i, p in enumerate(PERCENTILES)}
              for scope, array in groups.items()}
    result = {"description": "Exact per-chip reference-pixel percentiles; select when percentile is strictly greater than threshold",
              "percentile_method": "linear, numpy float64", "thresholds_mg_ha": list(THRESHOLDS),
              "counts": counts, "chip_counts": {s: len(v) for s, v in groups.items()},
              "source_split_sha256": {s: hashlib.sha256((DATA / f"{s}_Data_list.csv").read_bytes()).hexdigest() for s in splits}}
    with (OUTPUT / "counts.json").open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
