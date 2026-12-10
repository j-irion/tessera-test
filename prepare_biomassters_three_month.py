"""Prepare isolated March--May training views with fixed March validation and test."""
import csv
import filecmp
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from biomassters_three_month import MONTHS

ROOT = Path.home() / "tessera-test"
SOURCE = ROOT / "data/biomassters_paper_01"
SERIES = ROOT / "data/biomassters_timeseries_01"
OUTPUT = ROOT / "data/biomassters_3month_01"


def read_ids(path):
    with path.open(newline="") as f:
        return [row["chip_id"] for row in csv.DictReader(f)]


def validate_subsets(groups, val, test):
    full = groups["full"]
    if len(full) != 6531 or len(full) != len(set(full)) or len(val) != 1640 or len(test) != 2773:
        raise ValueError("Unexpected split size or duplicate training IDs")
    if set(full) & (set(val) | set(test)) or set(val) & set(test):
        raise ValueError("Chip split overlap")
    for key, expected in (("random10", 653), ("median90", 668)):
        chips = groups[key]
        if len(chips) != expected or len(set(chips)) != expected or not set(chips) <= set(full):
            raise ValueError(f"Invalid training subset: {key}")


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    groups = {"full": read_ids(SOURCE / "train_Data_list.csv"),
              "random10": json.loads((ROOT / "manifests/biomassters_random_seed234_01/random10.json").read_text())["chip_ids"],
              "median90": json.loads((ROOT / "manifests/biomassters_median90_train_01/subset_manifest.json").read_text())["training_chip_ids"]}
    val, test = (read_ids(SOURCE / f"{name}_Data_list.csv") for name in ("val", "test"))
    validate_subsets(groups, val, test)
    for i, chip in enumerate(val, 1):
        name = f"{chip}_S2_06.tif"
        if not filecmp.cmp(SOURCE / "train_features" / name, SERIES / "train_features" / name, shallow=False):
            raise ValueError(f"March validation image differs: {chip}")
        if i % 500 == 0 or i == len(val): print(f"Verified March validation imagery: {i}/{len(val)}", flush=True)
    sums = {k: np.zeros(11, dtype=np.float64) for k in groups}
    squares = {k: np.zeros(11, dtype=np.float64) for k in groups}
    counts = {k: 0 for k in groups}
    subsets = {k: set(v) for k, v in groups.items() if k != "full"}
    for i, chip in enumerate(groups["full"], 1):
        for month in MONTHS:
            path = SERIES / "train_features" / f"{chip}_S2_{month:02d}.tif"
            if not path.is_file(): raise FileNotFoundError(path)
            image = tifffile.imread(path)
            if image.shape != (256, 256, 11) or not np.isfinite(image).all():
                raise ValueError(f"Invalid optical imagery: {path}")
            pixels = image.reshape(-1, 11).astype(np.float64)
            total, sq = pixels.sum(axis=0), np.square(pixels).sum(axis=0)
            for key in ("full", *(k for k in subsets if chip in subsets[k])):
                sums[key] += total; squares[key] += sq; counts[key] += len(pixels)
        if i % 250 == 0 or i == len(groups["full"]):
            print(f"Validated three-month training imagery: {i}/{len(groups['full'])} chips", flush=True)
    statistics = {}
    for key in groups:
        if counts[key] != len(groups[key]) * len(MONTHS) * 256 * 256:
            raise ValueError(f"Unexpected statistics count: {key}")
        mean = sums[key] / counts[key]
        std = np.sqrt(np.maximum(0, squares[key] / counts[key] - mean**2))
        if not np.isfinite(std).all() or (std <= 0).any(): raise ValueError(f"Invalid normalization: {key}")
        statistics[key] = {"mean": mean.tolist(), "std": std.tolist(), "pixels": counts[key]}
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for key, chips in groups.items():
        view = OUTPUT / key; view.mkdir()
        for folder in ("train_features", "test_features", "train_agbm", "test_agbm"):
            target = (SERIES if folder == "train_features" else SOURCE) / folder
            if not target.is_dir(): raise FileNotFoundError(target)
            (view / folder).symlink_to(target, target_is_directory=True)
        with (view / "train_Data_list.csv").open("x", newline="") as f:
            writer = csv.writer(f); writer.writerow(["chip_id"]); writer.writerows([[c] for c in chips])
        for split in ("val", "test"):
            (view / f"{split}_Data_list.csv").write_bytes((SOURCE / f"{split}_Data_list.csv").read_bytes())
        ready = {"splits": {"train": len(chips), "val": len(val), "test": len(test)},
                 "training_months": list(MONTHS), "evaluation_month": 6,
                 "training_observations": len(chips) * len(MONTHS), "statistics": statistics[key],
                 "training_ids_sha256": hashlib.sha256("\n".join(chips).encode()).hexdigest(),
                 "reference_dataset": str(SOURCE)}
        with (view / "ready.json").open("x") as f:
            json.dump(ready, f, indent=2); f.write("\n")
    print(f"Prepared datasets in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
