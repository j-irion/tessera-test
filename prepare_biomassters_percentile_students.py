"""Prepare spring student subsets using saved training-pixel percentiles."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import biomassters_kd as kd
from analyze_biomassters_median_subsets import DATA, read_splits

ROOT = Path.home() / "tessera-test"
PERCENTILES = ROOT / "results/biomassters_percentile_counts_01"
MATCHED = ROOT / "results/biomassters_percentile_matched_ecdf_01/metadata.json"
SOURCE_RUN = ROOT / "data/runs/biomassters_3month_01/students"
TEACHERS = ROOT / "data/runs/biomassters_3month_01/teachers/full"
OUTPUT = ROOT / "data/runs/biomassters_3month_percentile_students_01"
RULES = {"p75_145": (75, 145, 670), "p95_268": (95, 268, 649)}


def selected_ids(rows, percentile, threshold):
    ids = []
    for row in rows:
        value = float(row[f"p{percentile}_mg_ha"])
        if not math.isfinite(value): raise ValueError("Non-finite training percentile")
        if value > threshold: ids.append(row["chip_id"])
    if len(ids) != len(set(ids)): raise ValueError("Duplicate selected chips")
    return ids


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    splits = read_splits(); counts = json.loads((PERCENTILES / "counts.json").read_text())
    if hashlib.sha256((DATA / "train_Data_list.csv").read_bytes()).hexdigest() != counts["source_split_sha256"]["train"]:
        raise ValueError("Training split differs from saved percentile analysis")
    with (PERCENTILES / "per_chip_percentiles.csv").open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == "train"]
    if [r["chip_id"] for r in rows] != splits["train"]: raise ValueError("Training chip ordering differs")
    subsets = {name: selected_ids(rows, percentile, threshold) for name, (percentile, threshold, _) in RULES.items()}
    median = selected_ids(rows, 50, 90)
    previous = json.loads((ROOT / "manifests/biomassters_median90_train_01/subset_manifest.json").read_text())
    if median != previous["training_chip_ids"]: raise ValueError("Median-90 selection differs")
    matched = json.loads(MATCHED.read_text())
    if (len(set(median) & set(subsets["p75_145"])) != matched["overlap_counts"]["p50_p75"]
            or len(set(median) & set(subsets["p95_268"])) != matched["overlap_counts"]["p50_p95"]
            or len(set(subsets["p75_145"]) & set(subsets["p95_268"])) != matched["overlap_counts"]["p75_p95"]):
        raise ValueError("Selections differ from the saved percentile comparison")
    heldout = set(splits["val"]) | set(splits["test"])
    for name, (_, _, expected) in RULES.items():
        if len(subsets[name]) != expected or set(subsets[name]) & heldout:
            raise ValueError(f"Unexpected subset size or held-out chip: {name}")
    cache = SOURCE_RUN / "cache"
    for name in kd.SPECS:
        meta = json.loads((cache / f"{name}.json").read_text())
        checkpoints = list((TEACHERS / name).rglob("checkpoint__best.pth"))
        if (len(checkpoints) != 1 or meta["checkpoint"] != str(checkpoints[0]) or meta["train_ids_sha256"] != kd.hash_ids(splits["train"])
                or meta["shape"] != [19593, 256, 256] or meta["training_months"] != [6, 7, 8]
                or meta["order"] != "chip-major, month-minor"):
            raise ValueError(f"Invalid full-data teacher cache: {name}")
        array = np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if list(array.shape) != meta["shape"] or array.dtype != np.float32: raise ValueError(f"Invalid cache: {name}")
        del array
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "cache").symlink_to(cache, target_is_directory=True)
    plan = {"subsets": {}, "training_months": [6, 7, 8], "evaluation_month": 6,
            "normalization": "full three-month training imagery", "selection_labels": "training reference maps"}
    for name, (percentile, threshold, _) in RULES.items():
        path = OUTPUT / f"{name}.json"
        with path.open("x") as f:
            json.dump({"seed": 234, "percentile": percentile, "threshold_mg_ha": threshold,
                       "comparison": "strictly_greater_than", "chip_ids": subsets[name]}, f, indent=2); f.write("\n")
        plan["subsets"][name] = {"chips": len(subsets[name]), "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with (OUTPUT / "replication_plan.json").open("x") as f:
        json.dump(plan, f, indent=2); f.write("\n")
    print("Prepared percentile subsets:", {name: len(ids) for name, ids in subsets.items()}, flush=True)


if __name__ == "__main__":
    main()
