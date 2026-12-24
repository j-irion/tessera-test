"""Evaluate one spring CNN teacher or its KD student by reference biomass bin."""
import argparse
import json
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import DATA, PANGAEA, SEED, SPECS, Student, encoder_config_path, fix_seed, student_bands
from evaluate_biomassters_subset_bins import evaluate, read_test_rmse
from evaluate_biomassters_three_month_bins import configuration, validate_ready
from evaluate_biomassters_three_month_kd_bins import validate_metrics

ROOT = Path.home() / "tessera-test"
VIEWS = ROOT / "data/biomassters_3month_01"
RUN = ROOT / "data/runs/biomassters_spring_cnn_01"
REFERENCE = ROOT / "results/biomassters_bin_rmse_01/results.json"


def main():
    p = argparse.ArgumentParser(); p.add_argument("kind", choices=("teacher", "student"))
    p.add_argument("model", choices=("convnext_xl", "resnet50")); p.add_argument("budget", choices=("full", "random10"))
    args = p.parse_args(); output = RUN / "evaluation" / args.kind / f"{args.model}_{args.budget}.json"
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise RuntimeError("CUDA unavailable or less than 10 GiB free")
    chips = 6531 if args.budget == "full" else 653
    view = VIEWS / args.budget; ready = json.loads((view / "ready.json").read_text()); validate_ready(ready, chips)
    if (view / "test_Data_list.csv").read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
        raise ValueError("Test split differs from the original experiment")
    stats = ready["statistics"] if args.kind == "teacher" else json.loads((VIEWS / "full/ready.json").read_text())["statistics"]
    cfg = configuration(view, stats); test = instantiate(cfg, split="test")
    if len(test) != 2773: raise ValueError("Unexpected test set size")
    counts = json.loads(REFERENCE.read_text())["bin_counts"]; fix_seed(SEED)
    if args.kind == "teacher":
        run = RUN / "teachers" / args.budget / args.model / args.model
        checkpoints = list(run.rglob("checkpoint__best.pth"))
        if len(checkpoints) != 1: raise ValueError(f"Expected one best checkpoint: {run}")
        enc_name, _, _, bands = SPECS[args.model]
        encoder = OmegaConf.load(encoder_config_path(enc_name)); encoder.input_bands = {"optical": bands}
        model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(encoder), finetune=True)
        checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(checkpoint["model"], strict=True); epoch = int(checkpoint["epoch"]); del checkpoint
        expected = read_test_rmse((run / "launcher.log").read_text(errors="replace"))
        result = evaluate(model, test, cfg, bands, expected, True, counts, f"{args.model}_{args.budget}", int(encoder.input_size))
        result.update({"checkpoint": str(checkpoints[0]), "checkpoint_epoch": epoch, "training_chips": chips,
                       "normalization": "subset three-month training imagery"})
    else:
        run = RUN / "students/students" / f"{args.model}_{args.budget}"
        info = json.loads((run / "metrics.json").read_text()); validate_metrics(info, args.model, args.budget, chips)
        model = Student(len(student_bands(cfg)))
        model.load_state_dict(torch.load(run / "student_best.pth", map_location="cpu", weights_only=True), strict=True)
        result = evaluate(model, test, cfg, student_bands(cfg), float(info["test_rmse"]), False, counts, f"{args.model}_{args.budget}")
        result.update({"checkpoint": str(run / "student_best.pth"), "checkpoint_epoch": info["best_epoch"], "training_chips": chips,
                       "normalization": "full three-month training imagery"})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f: json.dump(result, f, indent=2); f.write("\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__": main()
