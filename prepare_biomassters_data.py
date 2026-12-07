"""Prepare official BioMassters splits for single-temporal Sentinel-2 training."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import tifffile

from download_biomassters_archives import NAMES, REPO, REVISION

ARCHIVES = Path.home() / "tessera-test/data/biomassters_archive_01"
DATA = Path.home() / "tessera-test/data/biomassters_paper_01"
SPLITS = {"train": "train", "validate": "val", "test": "test"}


def select_chips(rows):
    groups = defaultdict(set)
    all_splits = defaultdict(set)
    for row in rows:
        if not re.fullmatch(r"[0-9a-f]{8}", row["chip_id"]):
            raise ValueError(f"Invalid BioMassters chip ID: {row['chip_id']}")
        if row["split"] not in SPLITS:
            raise ValueError(f"Unknown split {row['split']}")
        all_splits[row["chip_id"]].add(row["split"])
        if row["satellite"] == "S2" and row["filename"] == f"{row['chip_id']}_S2_06.tif":
            groups[SPLITS[row["split"]]].add(row["chip_id"])
    if any(len(s) != 1 for s in all_splits.values()):
        raise ValueError("A chip occurs in multiple official splits")
    if any(not groups[s] for s in SPLITS.values()):
        raise ValueError("No eligible chips in one or more splits")
    return {s: sorted(groups[s]) for s in SPLITS.values()}


def verify_archives():
    manifest = json.loads((ARCHIVES / "manifest.json").read_text())
    if (manifest.get("repo") != REPO or manifest.get("revision") != REVISION or
            [item["name"] for item in manifest.get("files", [])] != NAMES):
        raise ValueError("Unexpected BioMassters archive manifest")
    for item in manifest["files"]:
        path = ARCHIVES / item["name"]
        if not path.is_file() or path.stat().st_size != item["size"] or Path(str(path) + ".aria2").exists():
            raise RuntimeError(f"Archive missing or download incomplete: {path}")
        print(f"Verifying {path.name} ({item['size']:,} bytes)", flush=True)
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != item["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {path}")


def extract_targets():
    with zipfile.ZipFile(ARCHIVES / "train_agbm.zip") as z:
        for entry in z.infolist():
            p = Path(entry.filename)
            if p.is_absolute() or ".." in p.parts or p.parts[0] != "train_agbm":
                raise ValueError(f"Unexpected target archive path: {p}")
        z.extractall(DATA)
    with tarfile.open(ARCHIVES / "test_agbm.tar") as t:
        for entry in t:
            p = Path(entry.name)
            if p.is_absolute() or ".." in p.parts or p.parts[0] != "test_agbm" or not (entry.isfile() or entry.isdir()):
                raise ValueError(f"Unexpected target archive entry: {p}")
        t.extractall(DATA, filter="data")


def extract_features(archive_name, directory, chips, zip_exe):
    extract_selected_features(archive_name, directory, [f"{chip}_S2_06.tif" for chip in chips], zip_exe)


def extract_selected_features(archive_name, directory, filenames, zip_exe):
    target_dir = DATA / directory
    if target_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {target_dir}")
    if any(not re.fullmatch(r"[0-9a-f]{8}_S2_(0[0-9]|1[01])\.tif", name) for name in filenames):
        raise ValueError("Invalid BioMassters optical filename")
    archive = ARCHIVES / archive_name
    wanted = set(filenames)
    if len(wanted) != len(filenames):
        raise ValueError("Duplicate filenames requested")
    found = {}
    duplicates = set()
    with subprocess.Popen([zip_exe, "l", "-slt", "-ba", str(archive)], stdout=subprocess.PIPE,
                          text=True) as listing:
        for line in listing.stdout:
            if line.startswith("Path = "):
                path = Path(line.removeprefix("Path = ").strip())
                if path.name in wanted and path.parent.name == directory:
                    if path.name in found:
                        duplicates.add(path.name)
                    found[path.name] = str(path)
        if listing.wait() != 0:
            raise RuntimeError(f"Cannot list archive {archive}")
    if duplicates:
        raise ValueError(f"Duplicate archive entries, e.g. {next(iter(duplicates))}")
    if len(found) != len(wanted):
        raise FileNotFoundError(f"Missing {len(wanted) - len(found)} requested images in {archive}")
    file_list = DATA / f"{directory}_selected_files.txt"
    with file_list.open("x") as f:
        for name in sorted(wanted):
            f.write(found[name] + "\n")
    target_dir.mkdir(exist_ok=False)
    print(f"Extracting {len(filenames)} selected images from {archive_name}", flush=True)
    subprocess.run([zip_exe, "e", str(archive), f"-o{target_dir}", "-aos", "-bsp1", "-bb0",
                    f"@{file_list}"], check=True)
    missing = [name for name in filenames if not (target_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} selected {directory} images, e.g. {missing[0]}")


def validate_and_stats(groups):
    sums = np.zeros(11, np.float64); squares = np.zeros(11, np.float64); count = 0
    for split, chips in groups.items():
        source = "test" if split == "test" else "train"
        for i, chip in enumerate(chips, 1):
            label_path = DATA / f"{source}_agbm" / f"{chip}_agbm.tif"
            with rasterio.open(label_path) as label:
                target = label.read(1, masked=True)
                if target.shape != (256, 256) or np.ma.getmaskarray(target).any() or not np.isfinite(target.data).all():
                    raise ValueError(f"Unsupported invalid biomass labels in {label_path}; masked regression required")
            image_path = DATA / f"{source}_features" / f"{chip}_S2_06.tif"
            image = tifffile.imread(image_path)
            if image.shape != (256, 256, 11) or not np.isfinite(image).all():
                raise ValueError(f"Invalid optical imagery in {image_path}")
            if split == "train":
                pixels = image.reshape(-1, 11).astype(np.float64)
                sums += pixels.sum(axis=0); squares += (pixels * pixels).sum(axis=0); count += len(pixels)
            if i % 500 == 0 or i == len(chips):
                print(f"Validated {split}: {i}/{len(chips)}", flush=True)
    mean = sums / count
    std = np.sqrt(np.maximum(0, squares / count - mean**2))
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid training-only optical normalization statistics")
    return {"mean": mean.tolist(), "std": std.tolist(), "pixels": count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--7zip", required=True, dest="zip_exe", help="Path to 7-Zip executable with split-archive support")
    args = parser.parse_args()
    if DATA.exists():
        raise FileExistsError("Existing BioMassters preparation output; refusing to overwrite or mix data")
    verify_archives()
    with (ARCHIVES / "biomassters_chip_tracker.csv").open(newline="") as f:
        groups = select_chips(csv.DictReader(f))
    print("Official splits with available S2 month 06:", {k: len(v) for k, v in groups.items()}, flush=True)
    DATA.mkdir(parents=True, exist_ok=False)
    extract_targets()
    extract_features("train_features.zip", "train_features", sorted(groups["train"] + groups["val"]), args.zip_exe)
    extract_features("test_features_splits.zip", "test_features", groups["test"], args.zip_exe)
    for split, chips in groups.items():
        with (DATA / f"{split}_Data_list.csv").open("x", newline="") as f:
            w = csv.writer(f); w.writerow(["chip_id"]); w.writerows([[c] for c in chips])
    stats = validate_and_stats(groups)
    with (DATA / "ready.json").open("x") as f:
        json.dump({"splits": {k: len(v) for k, v in groups.items()}, "month": 6,
                   "statistics": stats, "official_split_source": "ibm-nasa-geospatial/BioMassters"}, f, indent=2)
        f.write("\n")
    print(f"BioMassters ready at {DATA}", flush=True)


if __name__ == "__main__":
    main()
