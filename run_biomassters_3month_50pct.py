"""Prepare and train spring 50% students on the two saved one-month halves."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import biomassters_kd as kd

ROOT = Path.home() / "tessera-test"
SOURCE = ROOT / "manifests/biomassters_random_seed234_01"
DATA = ROOT / "data/biomassters_3month_01/full"
CACHE = ROOT / "data/runs/biomassters_3month_01/students/cache"
TEACHERS = ROOT / "data/runs/biomassters_3month_01/teachers/full"
RUN = ROOT / "data/runs/biomassters_3month_50pct_students_01"
BUDGETS = ("random50", "random50_02")


def validate_halves(full, first, second):
    if len(full) != len(set(full)) or len(first) != len(set(first)) or len(second) != len(set(second)):
        raise ValueError("Duplicate chip IDs")
    if set(first) & set(second) or set(first) | set(second) != set(full) or abs(len(first) - len(second)) > 1:
        raise ValueError("50% folds must partition the training chips")


def prepare():
    if RUN.exists(): raise FileExistsError(f"Refusing to overwrite {RUN}")
    with (DATA / "train_Data_list.csv").open(newline="") as f:
        full = [row["chip_id"] for row in csv.DictReader(f)]
    plan = json.loads((SOURCE / "replication_plan.json").read_text())
    if plan["seed"] != kd.SEED or plan["training_order_sha256"] != kd.hash_ids(full):
        raise ValueError("Saved folds do not match the three-month training chips")
    manifests = {}
    for budget in BUDGETS:
        data = (SOURCE / f"{budget}.json").read_bytes(); meta = plan["subsets"][budget]
        if hashlib.sha256(data).hexdigest() != meta["manifest_sha256"]: raise ValueError(f"Manifest checksum mismatch: {budget}")
        values = json.loads(data)
        if values["seed"] != kd.SEED or len(values["chip_ids"]) != meta["count"] or kd.hash_ids(values["chip_ids"]) != meta["ordered_chip_ids_sha256"]:
            raise ValueError(f"Invalid saved fold: {budget}")
        manifests[budget] = (data, values["chip_ids"])
    validate_halves(full, manifests[BUDGETS[0]][1], manifests[BUDGETS[1]][1])
    ready = json.loads((DATA / "ready.json").read_text())
    if ready["training_months"] != [6, 7, 8] or ready["splits"] != {"train": 6531, "val": 1640, "test": 2773}:
        raise ValueError("Unexpected spring dataset")
    for split in ("val", "test"):
        if (DATA / f"{split}_Data_list.csv").read_bytes() != (kd.DATA / f"{split}_Data_list.csv").read_bytes():
            raise ValueError(f"Original {split} split differs")
    for name in kd.SPECS:
        meta = json.loads((CACHE / f"{name}.json").read_text()); checkpoints = list((TEACHERS / name).rglob("checkpoint__best.pth"))
        if (len(checkpoints) != 1 or meta["checkpoint"] != str(checkpoints[0]) or meta["train_ids_sha256"] != kd.hash_ids(full)
                or meta["shape"] != [19593, 256, 256] or meta["training_months"] != [6, 7, 8]
                or meta["order"] != "chip-major, month-minor"):
            raise ValueError(f"Invalid spring full-data teacher cache: {name}")
        array = np.load(CACHE / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if list(array.shape) != meta["shape"] or array.dtype != np.float32: raise ValueError(f"Invalid cache: {name}")
        del array
    RUN.mkdir(parents=True, exist_ok=False)
    (RUN / "cache").symlink_to(CACHE, target_is_directory=True)
    new_plan = {"seed": kd.SEED, "source_plan": str(SOURCE / "replication_plan.json"),
                "training_order_sha256": kd.hash_ids(full), "subsets": {}, "months": [6, 7, 8], "evaluation_month": 6,
                "normalization": "full three-month training imagery"}
    for budget, (data, chips) in manifests.items():
        (RUN / f"{budget}.json").write_bytes(data)
        new_plan["subsets"][budget] = {"manifest_sha256": hashlib.sha256(data).hexdigest(), "chips": len(chips)}
    with (RUN / "replication_plan.json").open("x") as f:
        json.dump(new_plan, f, indent=2); f.write("\n")
    print("Prepared disjoint spring 50% folds:", {k: len(v[1]) for k, v in manifests.items()}, flush=True)


def train(method, budget):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    kd.RUN = RUN; kd.TEACHERS = TEACHERS; kd.fix_seed(kd.SEED)
    cfg = kd.configurations(); cfg._target_ = "biomassters_three_month.ThreeMonthBioMassters"
    cfg.root_path = str(DATA); stats = json.loads((DATA / "ready.json").read_text())["statistics"]
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    kd.train(method, budget, cfg, three_month=True)


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    student = sub.add_parser("train"); student.add_argument("method", choices=("supervised", *kd.SPECS))
    student.add_argument("budget", choices=BUDGETS)
    args = parser.parse_args()
    if args.action == "prepare": prepare()
    else: train(args.method, args.budget)


if __name__ == "__main__":
    main()
