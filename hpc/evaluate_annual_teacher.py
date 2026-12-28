"""Evaluate an HPC annual teacher by season and reference biomass on the common test chips."""
import argparse
import json
import math
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import PANGAEA, SEED, SPECS, encoder_config_path, fix_seed
from biomassters_year_seasons import SEASONS
from evaluate_biomassters_subset_bins import read_test_rmse
from evaluate_biomassters_year_seasons import config, evaluate

ROOT = Path.home() / "tessera-test"
RUN = ROOT / "data/runs/biomassters_year_teachers_hpc_01"
REFERENCE = ROOT / "results/biomassters_year_seasons_eval_01/results.json"


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("model", choices=("ssl4eo", "dofa", "resnet50", "convnext_xl"))
    parser.add_argument("--run-root", type=Path, default=RUN); args = parser.parse_args()
    output = args.run_root / "evaluation" / f"{args.model}.json"
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise RuntimeError("CUDA unavailable or insufficient free GPU memory")
    run = args.run_root / args.model / args.model
    checkpoints = list(run.rglob("checkpoint__best.pth"))
    if len(checkpoints) != 1: raise ValueError(f"Expected one best checkpoint: {run}")
    enc_name, _, _, bands = SPECS[args.model]
    enc = OmegaConf.load(encoder_config_path(enc_name)); enc.input_bands = {"optical": bands}
    model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(enc), finetune=True)
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(checkpoint["model"], strict=True); epoch = int(checkpoint["epoch"]); del checkpoint
    previous = json.loads(REFERENCE.read_text())["results"]; results = {}; total_sse = 0.; total_pixels = 0
    fix_seed(SEED)
    for season in SEASONS:
        cfg = config(season); test = instantiate(cfg, split="test"); expected = previous[f"teacher_{season}"]
        if len(test.id_list) != 2773 or len(test) != expected["observations"]:
            raise ValueError(f"Seasonal test data differ: {season}")
        cnn = args.model in ("resnet50", "convnext_xl")
        result = evaluate(model, test, cfg, bands, True, f"{args.model}_{season}",
                          input_size=int(enc.input_size), batch_size=1 if cnn else None)
        if result["counts"] != expected["counts"] or result["chip_count"] != 2773:
            raise ValueError(f"Seasonal test pixels differ: {season}")
        results[season] = result
        total_sse += sum(result["raw_five_bin_squared_errors"]); total_pixels += sum(result["raw_five_bin_counts"])
    overall = math.sqrt(total_sse / total_pixels)
    previous_test = read_test_rmse((run / "launcher.log").read_text(errors="replace"))
    if abs(overall - previous_test) > .0011: raise ValueError("Seasonal aggregate differs from saved test RMSE")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump({"model": args.model, "seed": SEED, "checkpoint": str(checkpoints[0]), "checkpoint_epoch": epoch,
                   "overall_pixel_rmse": overall, "saved_test_rmse": previous_test, "seasons": results}, f, indent=2); f.write("\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__": main()
