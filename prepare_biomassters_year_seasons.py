"""Prepare official BioMassters chip splits for annual and seasonal experiments."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from biomassters_year_seasons import SEASONS

ROOT = Path.home() / "tessera-test"
SOURCE = ROOT / "data/biomassters_timeseries_01"
TRACKER = ROOT / "data/biomassters_archive_01/biomassters_chip_tracker.csv"
OUTPUT = ROOT / "data/biomassters_year_seasons_01"
OFFICIAL = {"train": "train", "val": "validate", "test": "test"}
MONTH_NAMES = ("September", "October", "November", "December", "January", "February",
               "March", "April", "May", "June", "July", "August")


def read_ids(path):
    with path.open(newline="") as f:
        return [r["chip_id"] for r in csv.DictReader(f)]


def common_season_ids(ids, months_by_chip):
    return [chip for chip in ids if all(any(m in months_by_chip[chip] for m in months) for months in SEASONS.values())]


def observation_hash(ids, months_by_chip):
    rows = (f"{chip}:{m:02d}" for chip in ids for m in range(12) if m in months_by_chip[chip])
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source_ready = json.loads((SOURCE / "ready.json").read_text())
    ids = {s: read_ids(SOURCE / f"{s}_Data_list.csv") for s in OFFICIAL}
    seen = set()
    for split, chips in ids.items():
        if len(chips) != source_ready["splits"][split] or len(chips) != len(set(chips)) or seen.intersection(chips):
            raise ValueError(f"Invalid or overlapping split: {split}")
        seen.update(chips)
    wanted = {OFFICIAL[s]: set(v) for s, v in ids.items()}
    available = {s: defaultdict(set) for s in OFFICIAL}; cloud = {s: {} for s in OFFICIAL}
    reverse = {v: k for k, v in OFFICIAL.items()}
    with TRACKER.open(newline="") as f:
        for row in csv.DictReader(f):
            original = row["split"]; chip = row["chip_id"]
            if row["satellite"] != "S2" or original not in wanted or chip not in wanted[original]: continue
            split = reverse[original]; name = row["filename"]
            if not name.startswith(f"{chip}_S2_") or not name.endswith(".tif"):
                raise ValueError(f"Invalid optical filename: {name}")
            month = int(name[-6:-4])
            if month not in range(12) or row["month"] != MONTH_NAMES[month] or month in available[split][chip]:
                raise ValueError(f"Invalid or duplicate month: {name}")
            available[split][chip].add(month)
            if row["cloud_percentage"]:
                cloud[split][(chip, month)] = float(row["cloud_percentage"])
    summary = {}
    for split, chips in ids.items():
        feature_dir = SOURCE / ("test_features" if split == "test" else "train_features")
        season_counts = {}
        for i, chip in enumerate(chips, 1):
            if not available[split][chip]: raise ValueError(f"No monthly imagery: {split}/{chip}")
            for month in range(12):
                present = (feature_dir / f"{chip}_S2_{month:02d}.tif").is_file()
                if present != (month in available[split][chip]): raise ValueError(f"Tracker/file mismatch: {split}/{chip}/{month}")
            if i % 1000 == 0 or i == len(chips): print(f"Verified {split} monthly availability: {i}/{len(chips)} chips", flush=True)
        for name, months in SEASONS.items():
            pairs = [(chip, m) for chip in chips for m in months if m in available[split][chip]]
            season_counts[name] = {"chips": sum(any(m in available[split][c] for m in months) for c in chips),
                                   "observations": len(pairs),
                                   "cloud_ge_95_percent": sum(cloud[split].get(pair, -1) >= 95 for pair in pairs)}
        common = common_season_ids(chips, available[split])
        summary[split] = {"chips": len(chips), "observations": sum(len(available[split][c]) for c in chips),
                          "common_season_chips": len(common), "seasons": season_counts,
                          "observation_sha256": observation_hash(chips, available[split])}
    stats = source_ready["statistics"]
    if stats["pixels"] != summary["train"]["observations"] * 256 * 256:
        raise ValueError("Full-year normalization statistics do not match training observations")
    for key in ("mean", "std"):
        if len(stats[key]) != 11 or not all(math.isfinite(x) and (key != "std" or x > 0) for x in stats[key]):
            raise ValueError(f"Invalid annual {key}")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for name in ("teacher", "students"):
        view = OUTPUT / name; view.mkdir()
        for folder in ("train_features", "test_features", "train_agbm", "test_agbm"):
            (view / folder).symlink_to(SOURCE / folder, target_is_directory=True)
        for split, chips in ids.items():
            selected = common_season_ids(chips, available[split]) if name == "students" and split in ("val", "test") else chips
            with (view / f"{split}_Data_list.csv").open("x", newline="") as f:
                writer = csv.writer(f); writer.writerow(["chip_id"]); writer.writerows([[c] for c in selected])
        selected_val = common_season_ids(ids["val"], available["val"]) if name == "students" else ids["val"]
        selected_test = common_season_ids(ids["test"], available["test"]) if name == "students" else ids["test"]
        ready = {"splits": {"train": len(ids["train"]), "val": len(selected_val), "test": len(selected_test)},
                 "statistics": stats, "training_observation_sha256": summary["train"]["observation_sha256"],
                 "year_months": list(range(12)), "seasons": SEASONS, "source_dataset": str(SOURCE)}
        with (view / "ready.json").open("x") as f:
            json.dump(ready, f, indent=2); f.write("\n")
    with (OUTPUT / "coverage.json").open("x") as f:
        json.dump({"source_dataset": str(SOURCE), "months": MONTH_NAMES, "splits": summary,
                   "student_evaluation": "chips with at least one observation in each season; all available images per season",
                   "cloud_filter": "none; availability counts include cloudy images"}, f, indent=2); f.write("\n")
    print("Prepared annual and seasonal views:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
