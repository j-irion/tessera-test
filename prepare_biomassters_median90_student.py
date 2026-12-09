"""Prepare an isolated manifest for the supervised median-90 student run."""
import csv
import hashlib
import json
import math
from pathlib import Path

from analyze_biomassters_median_subsets import DATA, read_splits

ROOT = Path.home() / "tessera-test"
SOURCE = ROOT / "data/biomassters_median90_train_01/subset_manifest.json"
ARCHIVED = ROOT / "manifests/biomassters_median90_train_01/subset_manifest.json"
OUTPUT = ROOT / "data/runs/biomassters_median90_supervised_student_01"


def validate_subset(manifest, splits):
    info = manifest["selection"]
    ids, medians = manifest["training_chip_ids"], manifest["training_median_mg_ha"]
    if info["threshold_mg_ha"] != 90 or info["comparison"] != "strictly_greater_than":
        raise ValueError("Unexpected selection rule")
    if len(ids) != 668 or len(ids) != len(set(ids)) or len(medians) != len(ids):
        raise ValueError("Unexpected subset size or duplicate chips")
    if not all(math.isfinite(m) and m > 90 for m in medians) or not set(ids) <= set(splits["train"]):
        raise ValueError("Invalid training selection")
    if set(ids) & (set(splits["val"]) | set(splits["test"])):
        raise ValueError("Subset overlaps validation or test")
    return ids


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    prepared = json.loads(SOURCE.read_text())
    if prepared != json.loads(ARCHIVED.read_text()):
        raise ValueError("Prepared and archived median-90 manifests differ")
    splits = read_splits(); chips = validate_subset(prepared, splits)
    csv_path = SOURCE.parent / "train_Data_list.csv"
    with csv_path.open(newline="") as f:
        if [row["chip_id"] for row in csv.DictReader(f)] != chips:
            raise ValueError("Prepared subset CSV does not match the saved IDs")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    payload = {"seed": 234, "method": "supervised; reference median >90 Mg/ha", "chip_ids": chips,
               "source_manifest_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
    path = OUTPUT / "median90.json"
    with path.open("x") as f:
        json.dump(payload, f, indent=2); f.write("\n")
    plan = {"subsets": {"median90": {"manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}},
            "normalization": "original full training split, matching prior supervised students",
            "reference_dataset": str(DATA)}
    with (OUTPUT / "replication_plan.json").open("x") as f:
        json.dump(plan, f, indent=2); f.write("\n")
    print(f"Prepared {len(chips)} training chips; full-train normalization; unchanged validation/test; {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
