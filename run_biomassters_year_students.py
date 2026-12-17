"""Cache the annual teacher and train seasonal supervised or KD students."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

import biomassters_kd as kd
from biomassters_year_seasons import SEASONS
from prepare_biomassters_year_seasons import OUTPUT as DATA, read_ids

ROOT = Path.home() / "tessera-test/data/runs/biomassters_year_seasons_01"
RUN = ROOT / "students"


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare"); sub.add_parser("cache")
    train = sub.add_parser("train"); train.add_argument("method", choices=("supervised", "terramind"))
    train.add_argument("season", choices=(*SEASONS, "year"))
    args = parser.parse_args()
    if args.action == "prepare":
        if RUN.exists(): raise FileExistsError(f"Refusing to overwrite {RUN}")
        chips = read_ids(DATA / "students/train_Data_list.csv")
        ready = json.loads((DATA / "students/ready.json").read_text())
        if len(chips) != ready["splits"]["train"] or len(chips) != len(set(chips)):
            raise ValueError("Invalid annual training chip list")
        RUN.mkdir(parents=True, exist_ok=False)
        plan = {"subsets": {}, "normalization": "full-year training imagery", "season_months": SEASONS,
                "training_observation_sha256": ready["training_observation_sha256"]}
        for name in ("full", *SEASONS):
            path = RUN / f"{name}.json"
            with path.open("x") as f:
                json.dump({"seed": kd.SEED, "chip_ids": chips}, f, indent=2); f.write("\n")
            plan["subsets"][name] = {"manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with (RUN / "replication_plan.json").open("x") as f:
            json.dump(plan, f, indent=2); f.write("\n")
        print(f"Prepared full-year student manifests in {RUN}", flush=True)
        return
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    kd.RUN = RUN; kd.TEACHERS = ROOT / "teacher"
    kd.fix_seed(kd.SEED)
    cfg = kd.configurations(); cfg._target_ = "biomassters_year_seasons.AnnualBioMassters"
    cfg.root_path = str(DATA / "students")
    stats = json.loads((DATA / "students/ready.json").read_text())["statistics"]
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    if args.action == "cache":
        kd.cache_teacher("terramind", cfg, annual=True)
    elif args.season == "year":
        expected = json.loads((RUN / "replication_plan.json").read_text())["subsets"]["full"]["manifest_sha256"]
        if hashlib.sha256((RUN / "full.json").read_bytes()).hexdigest() != expected:
            raise ValueError("Full-year student manifest checksum mismatch")
        kd.train(args.method, "full", cfg, annual=True)
    else:
        kd.train(args.method, args.season, cfg, season=args.season)


if __name__ == "__main__":
    main()
