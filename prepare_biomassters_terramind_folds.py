"""Prepare nine saved 10% folds with subset-specific one- and three-month statistics."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
import tifffile

from prepare_biomassters_three_month import MONTHS, read_ids

ROOT = Path.home() / "tessera-test"
SOURCE = ROOT / "data/biomassters_paper_01"
SERIES = ROOT / "data/biomassters_timeseries_01"
MANIFESTS = ROOT / "manifests/biomassters_random_seed234_01"
OUTPUT = ROOT / "data/biomassters_terramind_folds_01"
FOLDS = ("random10", *(f"random10_{i:02}" for i in range(2, 11)))


def load_folds(training, validation, test, manifests=MANIFESTS):
    plan = json.loads((manifests / "replication_plan.json").read_text())
    if plan["seed"] != 234 or plan["random10_partition"] != list(FOLDS):
        raise ValueError("Unexpected 10% replication plan")
    if len(training) != len(set(training)) or set(training) & (set(validation) | set(test)) or set(validation) & set(test):
        raise ValueError("Duplicate or overlapping chip splits")
    folds = {}
    for name in FOLDS:
        raw = (manifests / f"{name}.json").read_bytes(); info = plan["subsets"][name]
        if hashlib.sha256(raw).hexdigest() != info["manifest_sha256"]:
            raise ValueError(f"Manifest checksum mismatch: {name}")
        data = json.loads(raw); chips = data["chip_ids"]
        if data["seed"] != 234 or len(chips) != info["count"] or len(chips) != len(set(chips)) or not set(chips) <= set(training):
            raise ValueError(f"Invalid fold: {name}")
        folds[name] = chips
    flat = [chip for name in FOLDS for chip in folds[name]]
    if len(flat) != len(training) or len(set(flat)) != len(training) or set(flat) != set(training):
        raise ValueError("The 10% folds do not partition the training chips")
    return folds


def statistics(sums, squares, pixels):
    if pixels <= 0: raise ValueError("Invalid normalization pixel count")
    mean = sums / pixels; std = np.sqrt(np.maximum(0, squares / pixels - mean**2))
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid normalization statistics")
    return {"mean": mean.tolist(), "std": std.tolist(), "pixels": pixels}


def sums_for(image, path):
    if image.shape != (256, 256, 11) or not np.isfinite(image).all():
        raise ValueError(f"Invalid image: {path}")
    pixels = image.reshape(-1, 11).astype(np.float64)
    return pixels.sum(axis=0), np.square(pixels).sum(axis=0)


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    training, val, test = (read_ids(SOURCE / f"{s}_Data_list.csv") for s in ("train", "val", "test"))
    if (len(training), len(val), len(test)) != (6531, 1640, 2773): raise ValueError("Unexpected split sizes")
    folds = load_folds(training, val, test)
    all_stats = {}
    for name, chips in folds.items():
        sums = {"one_month": np.zeros(11), "three_month": np.zeros(11)}
        squares = {"one_month": np.zeros(11), "three_month": np.zeros(11)}
        for i, chip in enumerate(chips, 1):
            label_path = SOURCE / "train_agbm" / f"{chip}_agbm.tif"
            with rasterio.open(label_path) as label:
                target = label.read(1, masked=True)
                if target.shape != (256, 256) or np.ma.getmaskarray(target).any() or not np.isfinite(target.data).all():
                    raise ValueError(f"Invalid training reference: {label_path}")
            march_path = SOURCE / "train_features" / f"{chip}_S2_06.tif"
            march = tifffile.imread(march_path); a, b = sums_for(march, march_path)
            sums["one_month"] += a; squares["one_month"] += b
            for month in MONTHS:
                path = SERIES / "train_features" / f"{chip}_S2_{month:02d}.tif"
                image = tifffile.imread(path)
                if month == 6 and not np.array_equal(image, march): raise ValueError(f"March imagery differs: {chip}")
                c, d = (a, b) if month == 6 else sums_for(image, path)
                sums["three_month"] += c; squares["three_month"] += d
            if i % 200 == 0 or i == len(chips): print(f"Statistics {name}: {i}/{len(chips)} chips", flush=True)
        stats = {"one_month": statistics(sums["one_month"], squares["one_month"], len(chips)*256*256),
                 "three_month": statistics(sums["three_month"], squares["three_month"], len(chips)*3*256*256)}
        if name == "random10":
            original = {"one_month": ROOT / "data/biomassters_random10_teacher_train_01/ready.json",
                        "three_month": ROOT / "data/biomassters_3month_01/random10/ready.json"}
            for mode, path in original.items():
                reference = json.loads(path.read_text())["statistics"]
                if stats[mode]["pixels"] != reference["pixels"] or any(not np.allclose(stats[mode][k], reference[k], rtol=1e-10, atol=1e-8) for k in ("mean", "std")):
                    raise ValueError(f"Statistics differ from existing random10 baseline: {mode}")
            print("Verified statistics against both existing random10 teachers", flush=True)
        else:
            all_stats[name] = stats
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for mode in ("one_month", "three_month"):
        for name in FOLDS[1:]:
            chips = folds[name]; view = OUTPUT / mode / name; view.mkdir(parents=True)
            for folder in ("train_features", "test_features", "train_agbm", "test_agbm"):
                target = (SERIES if mode == "three_month" and folder == "train_features" else SOURCE) / folder
                if not target.is_dir(): raise FileNotFoundError(target)
                (view / folder).symlink_to(target, target_is_directory=True)
            with (view / "train_Data_list.csv").open("x", newline="") as f:
                writer = csv.writer(f); writer.writerow(["chip_id"]); writer.writerows([[c] for c in chips])
            for split in ("val", "test"): (view / f"{split}_Data_list.csv").write_bytes((SOURCE / f"{split}_Data_list.csv").read_bytes())
            ready = {"splits": {"train": len(chips), "val": len(val), "test": len(test)},
                     "statistics": all_stats[name][mode], "training_months": [6] if mode == "one_month" else list(MONTHS),
                     "evaluation_month": 6, "training_observations": len(chips)*(1 if mode == "one_month" else 3),
                     "training_ids_sha256": hashlib.sha256("\n".join(chips).encode()).hexdigest(),
                     "source_manifest_sha256": hashlib.sha256((MANIFESTS / f"{name}.json").read_bytes()).hexdigest()}
            (view / "ready.json").write_text(json.dumps(ready, indent=2) + "\n")
    (OUTPUT / "ready.json").write_text(json.dumps({"seed": 234, "folds": list(FOLDS[1:]), "modes": ["one_month", "three_month"],
        "baseline": "random10 previously trained", "normalization": "per-fold training imagery"}, indent=2) + "\n")
    print(f"Prepared 18 teacher datasets in {OUTPUT}", flush=True)


if __name__ == "__main__": main()
