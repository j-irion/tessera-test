"""Prepare all available Sentinel-2 months for BioMassters regression."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import tifffile

import prepare_biomassters_data as prep

ROOT = Path.home() / "tessera-test/data"
DATA = ROOT / "biomassters_timeseries_01"
PREVIOUS = ROOT / "biomassters_paper_01"
SPLITS = {"train": "train", "validate": "val", "test": "test"}


def select_sequences(rows):
    groups = {s: defaultdict(set) for s in SPLITS.values()}
    memberships = defaultdict(set)
    for row in rows:
        chip, split = row["chip_id"], row["split"]
        if not re.fullmatch(r"[0-9a-f]{8}", chip) or split not in SPLITS:
            raise ValueError(f"Invalid chip or split: {chip}, {split}")
        memberships[chip].add(split)
        if row["satellite"] == "S2":
            name = row["filename"]
            if not re.fullmatch(re.escape(chip) + r"_S2_(0[0-9]|1[01])\.tif", name):
                raise ValueError(f"Invalid optical filename: {name}")
            if name in groups[SPLITS[split]][chip]:
                raise ValueError(f"Duplicate optical image: {name}")
            groups[SPLITS[split]][chip].add(name)
    if any(len(s) != 1 for s in memberships.values()):
        raise ValueError("A chip occurs in multiple splits")
    if any(not groups[s] for s in groups):
        raise ValueError("One or more splits have no optical sequences")
    return {split: {chip: sorted(names) for chip, names in sorted(chips.items())} for split, chips in groups.items()}


def validate_and_stats(groups):
    sums = np.zeros(11, np.float64); squares = np.zeros(11, np.float64); count = 0
    for split, chips in groups.items():
        source = "test" if split == "test" else "train"
        nimages = 0
        for i, (chip, names) in enumerate(chips.items(), 1):
            label_path = DATA / f"{source}_agbm" / f"{chip}_agbm.tif"
            with rasterio.open(label_path) as label:
                target = label.read(1, masked=True)
                if target.shape != (256, 256) or np.ma.getmaskarray(target).any() or not np.isfinite(target.data).all():
                    raise ValueError(f"Unsupported invalid biomass labels in {label_path}")
            for name in names:
                image_path = DATA / f"{source}_features" / name
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                if split == "train":
                    image = tifffile.imread(image_path)
                    if image.shape != (256, 256, 11) or not np.isfinite(image).all():
                        raise ValueError(f"Invalid optical imagery in {image_path}")
                    pixels = image.reshape(-1, 11).astype(np.float64)
                    sums += pixels.sum(axis=0); squares += (pixels * pixels).sum(axis=0); count += len(pixels)
                nimages += 1
            if i % 250 == 0 or i == len(chips):
                print(f"Validated {split}: {i}/{len(chips)} chips, {nimages} images", flush=True)
    mean = sums / count; std = np.sqrt(np.maximum(0, squares/count - mean**2))
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid training-only optical normalization statistics")
    return {"mean": mean.tolist(), "std": std.tolist(), "pixels": count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--7zip", required=True, dest="zip_exe")
    args = parser.parse_args()
    if DATA.exists():
        raise FileExistsError(f"Refusing to overwrite {DATA}")
    if not (PREVIOUS / "ready.json").is_file():
        raise FileNotFoundError("Expected the previously prepared biomass target directories")
    prep.verify_archives()
    with (prep.ARCHIVES / "biomassters_chip_tracker.csv").open(newline="") as f:
        groups = select_sequences(csv.DictReader(f))
    print("Official time-series split chips:", {k: len(v) for k, v in groups.items()}, flush=True)
    DATA.mkdir(parents=True, exist_ok=False)
    for name in ("train_agbm", "test_agbm"):
        target = PREVIOUS / name
        if not target.is_dir():
            raise FileNotFoundError(target)
        (DATA / name).symlink_to(target, target_is_directory=True)
    prep.DATA = DATA
    train_files = sorted(name for split in ("train", "val") for names in groups[split].values() for name in names)
    test_files = sorted(name for names in groups["test"].values() for name in names)
    prep.extract_selected_features("train_features.zip", "train_features", train_files, args.zip_exe)
    prep.extract_selected_features("test_features_splits.zip", "test_features", test_files, args.zip_exe)
    for split, chips in groups.items():
        with (DATA / f"{split}_Data_list.csv").open("x", newline="") as f:
            w = csv.writer(f); w.writerow(["chip_id"]); w.writerows([[c] for c in chips])
    stats = validate_and_stats(groups)
    with (DATA / "ready.json").open("x") as f:
        json.dump({"splits": {k: len(v) for k, v in groups.items()}, "months": 12,
                   "statistics": stats, "official_split_source": "ibm-nasa-geospatial/BioMassters"}, f, indent=2)
        f.write("\n")
    print(f"BioMassters optical time series ready at {DATA}", flush=True)


if __name__ == "__main__":
    main()
