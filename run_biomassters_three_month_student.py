"""Run the existing supervised student on the three-month training views."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

import biomassters_kd as kd
from prepare_biomassters_three_month import OUTPUT as DATA, read_ids

RUN = Path.home() / "tessera-test/data/runs/biomassters_3month_01/students"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("budget", choices=("prepare", "full", "random10", "median90", "p75_145", "p95_268"))
    args = parser.parse_args()
    if args.budget == "prepare":
        if RUN.exists(): raise FileExistsError(f"Refusing to overwrite {RUN}")
        RUN.mkdir(parents=True, exist_ok=False)
        plan = {"subsets": {}, "normalization": "full three-month training imagery",
                "training_months": [6, 7, 8], "evaluation_month": 6}
        for budget in ("full", "random10", "median90"):
            chips = read_ids(DATA / budget / "train_Data_list.csv")
            info = json.loads((DATA / budget / "ready.json").read_text())
            if info["training_ids_sha256"] != kd.hash_ids(chips): raise ValueError(f"IDs differ: {budget}")
            path = RUN / f"{budget}.json"
            with path.open("x") as f:
                json.dump({"seed": kd.SEED, "chip_ids": chips}, f, indent=2); f.write("\n")
            plan["subsets"][budget] = {"manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with (RUN / "replication_plan.json").open("x") as f:
            json.dump(plan, f, indent=2); f.write("\n")
        print(f"Prepared student manifests in {RUN}", flush=True)
        return
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    kd.RUN = Path(os.environ.get("BIOMASSTERS_KD_RUN", str(RUN)))
    cfg = kd.configurations()
    cfg._target_ = "biomassters_three_month.ThreeMonthBioMassters"
    cfg.root_path = str(DATA / "full")
    stats = json.loads((DATA / "full/ready.json").read_text())["statistics"]
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    kd.train("supervised", args.budget, cfg, three_month=True)


if __name__ == "__main__":
    main()
