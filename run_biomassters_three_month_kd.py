"""Distil the full-data spring teachers into matched three-month students."""
import argparse
import json
import os
from pathlib import Path

import torch

import biomassters_kd as kd
from prepare_biomassters_three_month import OUTPUT as DATA
from run_biomassters_three_month_student import RUN


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    cache = sub.add_parser("cache"); cache.add_argument("teacher", choices=kd.SPECS)
    student = sub.add_parser("train"); student.add_argument("teacher", choices=kd.SPECS)
    student.add_argument("budget", choices=("full", "random10", "median90", "p75_145", "p95_268"))
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    kd.RUN = Path(os.environ.get("BIOMASSTERS_KD_RUN", str(RUN)))
    kd.TEACHERS = Path(os.environ.get("BIOMASSTERS_KD_TEACHERS", str(Path.home() / "tessera-test/data/runs/biomassters_3month_01/teachers/full")))
    kd.fix_seed(kd.SEED)
    cfg = kd.configurations()
    cfg._target_ = "biomassters_three_month.ThreeMonthBioMassters"
    cfg.root_path = str(DATA / "full")
    stats = json.loads((DATA / "full/ready.json").read_text())["statistics"]
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    if args.action == "cache":
        kd.cache_teacher(args.teacher, cfg, three_month=True)
    else:
        kd.train(args.teacher, args.budget, cfg, three_month=True)


if __name__ == "__main__":
    main()
