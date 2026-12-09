"""Prepare isolated March datasets for median-90 or saved random-10 teachers."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import rasterio

import prepare_biomassters_data as prep
from analyze_biomassters_median_subsets import DATA as SOURCE, read_splits, summarize_map

ROOT = Path.home() / "tessera-test"
OUTPUT = ROOT / "data/biomassters_median90_train_01"
RANDOM_OUTPUT = ROOT / "data/biomassters_random10_teacher_train_01"
RANDOM_MANIFEST = ROOT / "manifests/biomassters_random_seed234_01/random10.json"
RANDOM_PLAN = ROOT / "manifests/biomassters_random_seed234_01/replication_plan.json"
THRESHOLD = 90.0


def select_records(records):
    if len({chip for chip, _ in records}) != len(records):
        raise ValueError("Duplicate training chip IDs")
    if any(not np.isfinite(median) for _, median in records):
        raise ValueError("Non-finite training median")
    return [(chip, median) for chip, median in records if median > THRESHOLD]


def random_training_chips(manifest, plan, training):
    contents = manifest.read_bytes()
    expected = json.loads(plan.read_text())["subsets"]["random10"]["manifest_sha256"]
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError("Random-subset manifest checksum mismatch")
    data = json.loads(contents); chips = data["chip_ids"]
    if data["seed"] != 234 or len(chips) != 653 or len(set(chips)) != len(chips) or not set(chips) <= set(training):
        raise ValueError("Invalid random-10 training subset")
    return chips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random10", action="store_true", help="Use the saved student random10 subset")
    args = parser.parse_args()
    output = RANDOM_OUTPUT if args.random10 else OUTPUT
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    splits = read_splits()
    extra = {}
    if args.random10:
        chips = random_training_chips(RANDOM_MANIFEST, RANDOM_PLAN, splits["train"])
        selection = {"split": "train", "method": "existing student random10 subset", "seed": 234,
                     "source_manifest": str(RANDOM_MANIFEST), "source_manifest_sha256": hashlib.sha256(RANDOM_MANIFEST.read_bytes()).hexdigest(),
                     "source_dataset": str(SOURCE)}
    else:
        records = []
        for i, chip in enumerate(splits["train"], 1):
            with rasterio.open(SOURCE / "train_agbm" / f"{chip}_agbm.tif") as src:
                y = src.read(1, masked=True)
                if y.shape != (256, 256) or np.ma.getmaskarray(y).any():
                    raise ValueError(f"Invalid reference target: {chip}")
                median, _ = summarize_map(y.data)
            records.append((chip, median))
            if i % 500 == 0 or i == len(splits["train"]):
                print(f"Scanned training reference maps: {i}/{len(splits['train'])}", flush=True)
        selected = select_records(records)
        if len(selected) != 668:
            raise ValueError(f"Expected 668 selected training chips, got {len(selected)}")
        chips = [chip for chip, _ in selected]
        selection = {"split": "train", "threshold_mg_ha": THRESHOLD, "comparison": "strictly_greater_than",
                     "statistic": "median_reference_pixel_biomass", "source_dataset": str(SOURCE)}
        extra["training_median_mg_ha"] = [median for _, median in selected]
    if set(chips) & (set(splits["val"]) | set(splits["test"])):
        raise ValueError("Selected training IDs overlap validation or test")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("train_features", "train_agbm", "test_features", "test_agbm"):
        target = SOURCE / folder
        if not target.is_dir(): raise FileNotFoundError(target)
        (output / folder).symlink_to(target, target_is_directory=True)
    with (output / "train_Data_list.csv").open("x", newline="") as f:
        writer = csv.writer(f); writer.writerow(["chip_id"]); writer.writerows([[chip] for chip in chips])
    for split in ("val", "test"):
        shutil.copyfile(SOURCE / f"{split}_Data_list.csv", output / f"{split}_Data_list.csv")
    groups = {"train": chips, "val": splits["val"], "test": splits["test"]}
    prep.DATA = output
    stats = prep.validate_and_stats(groups)
    source_ready = json.loads((SOURCE / "ready.json").read_text())
    source_ready["splits"] = {key: len(value) for key, value in groups.items()}
    source_ready["statistics"] = stats; source_ready["selection"] = selection
    with (output / "subset_manifest.json").open("x") as f:
        json.dump({"selection": selection, "source_train_manifest_sha256": hashlib.sha256((SOURCE / "train_Data_list.csv").read_bytes()).hexdigest(),
                   "training_chip_ids": chips, **extra}, f, indent=2); f.write("\n")
    with (output / "ready.json").open("x") as f:
        json.dump(source_ready, f, indent=2); f.write("\n")
    print(f"Prepared {len(chips)} training chips; validation={len(splits['val'])}, test={len(splits['test'])}; output={output}", flush=True)


if __name__ == "__main__":
    main()
