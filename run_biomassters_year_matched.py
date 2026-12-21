"""Train matched-budget year-round students with spring validation."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from hydra.utils import instantiate

import biomassters_kd as kd
from prepare_biomassters_year_seasons import OUTPUT as DATA
from prepare_biomassters_year_matched import OUTPUT as RUN, SOURCE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("supervised", "terramind"))
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    kd.RUN = RUN; kd.TEACHERS = SOURCE / "teacher"
    cfg = kd.configurations(); cfg._target_ = "biomassters_year_seasons.AnnualBioMassters"
    cfg.root_path = str(DATA / "students")
    ready = json.loads((DATA / "students/ready.json").read_text()); stats = ready["statistics"]
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    plan = json.loads((RUN / "replication_plan.json").read_text()); path = RUN / "selection.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != plan["selection_sha256"]:
        raise ValueError("Matched observation selection checksum mismatch")
    selection = json.loads(path.read_text()); raw = instantiate(cfg, split="train"); chips = kd.ids(raw)
    indices = selection["indices"]
    if (selection["training_observation_sha256"] != kd.hash_annual_observations(raw)
            or len(indices) != 20433 or len(set(indices)) != len(indices) or any(type(i) is not int or i < 0 or i >= len(raw) for i in indices)):
        raise ValueError("Matched selection does not match the annual dataset")
    tokens = [f"{chips[raw.observations[i][0]]}:{raw.observations[i][1]:02d}" for i in indices]
    if tokens != selection["chip_months"] or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != selection["selected_observation_sha256"]:
        raise ValueError("Matched chip-month observation ordering changed")
    kd.fix_seed(kd.SEED)
    kd.train(args.method, "matched_year", cfg, annual=True, observation_indices=indices, eval_season="spring")


if __name__ == "__main__":
    main()
