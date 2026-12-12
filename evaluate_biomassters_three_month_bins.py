"""Evaluate three-month teachers and supervised students on the March test bins."""
import json
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import DATA, PANGAEA, SEED, SPECS, Student, fix_seed, student_bands
from evaluate_biomassters_subset_bins import evaluate, read_test_rmse

ROOT = Path.home() / "tessera-test"
VIEWS = ROOT / "data/biomassters_3month_01"
RUN = ROOT / "data/runs/biomassters_3month_01"
OUTPUT = ROOT / "data/runs/biomassters_3month_bins_01"
REFERENCE = ROOT / "results/biomassters_bin_rmse_01/results.json"


def validate_ready(ready, chips):
    if (ready["splits"] != {"train": chips, "val": 1640, "test": 2773}
            or ready["training_months"] != [6, 7, 8] or ready["evaluation_month"] != 6
            or ready["training_observations"] != 3 * chips):
        raise ValueError("Unexpected three-month dataset metadata")


def configuration(view, stats):
    cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
    cfg.root_path = str(view); cfg.multi_temporal = 1; cfg.temp = 6
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    return cfg


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free")
    counts = json.loads(REFERENCE.read_text())["bin_counts"]
    full_stats = json.loads((VIEWS / "full/ready.json").read_text())["statistics"]
    OUTPUT.mkdir(parents=True, exist_ok=False)
    results = {}; fix_seed(SEED)
    for subset, chips in (("full", 6531), ("random10", 653), ("median90", 668)):
        view = VIEWS / subset; ready = json.loads((view / "ready.json").read_text())
        validate_ready(ready, chips)
        if (view / "test_Data_list.csv").read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
            raise ValueError(f"Test split differs: {subset}")
        cfg = configuration(view, ready["statistics"]); test = instantiate(cfg, split="test")
        if len(test) != 2773: raise ValueError("Unexpected test set size")
        for name in ("ssl4eo", "dofa", "terramind"):
            run = RUN / "teachers" / subset / name
            checkpoints = list(run.rglob("checkpoint__best.pth"))
            if len(checkpoints) != 1: raise ValueError(f"Expected one best checkpoint: {run}")
            enc_name, _, _, bands = SPECS[name]
            encoder = OmegaConf.load(PANGAEA / "configs/encoder" / (enc_name + ".yaml")); encoder.input_bands = {"optical": bands}
            model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(encoder), finetune=True)
            checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
            model.load_state_dict(checkpoint["model"], strict=True); epoch = int(checkpoint["epoch"]); del checkpoint
            key = f"{name}_{subset}"
            result = evaluate(model, test, cfg, bands, read_test_rmse((run / "launcher.log").read_text(errors="replace")), True, counts, key)
            result.update({"checkpoint": str(checkpoints[0]), "checkpoint_epoch": epoch, "training_chips": chips,
                           "normalization": "subset three-month training imagery"})
            results[key] = result
            with (OUTPUT / f"{key}.json").open("x") as f:
                json.dump(result, f, indent=2); f.write("\n")
            del model
            torch.cuda.empty_cache()
        student_cfg = configuration(view, full_stats); student_test = instantiate(student_cfg, split="test")
        run = RUN / "students/students" / f"supervised_{subset}"
        info = json.loads((run / "metrics.json").read_text())
        if (info["teacher"] is not None or info["budget"] != subset or info["train_chips"] != chips
                or info["seed"] != SEED or info["training_months"] != [6, 7, 8] or info["evaluation_month"] != 6):
            raise ValueError(f"Unexpected supervised student metadata: {subset}")
        model = Student(len(student_bands(student_cfg)))
        model.load_state_dict(torch.load(run / "student_best.pth", map_location="cpu", weights_only=True), strict=True)
        key = f"supervised_{subset}"
        result = evaluate(model, student_test, student_cfg, student_bands(student_cfg), float(info["test_rmse"]), False, counts, key)
        result.update({"checkpoint": str(run / "student_best.pth"), "checkpoint_epoch": info["best_epoch"], "training_chips": chips,
                       "normalization": "full three-month training imagery"})
        results[key] = result
        with (OUTPUT / f"{key}.json").open("x") as f:
            json.dump(result, f, indent=2); f.write("\n")
        del model
        torch.cuda.empty_cache()
    with (OUTPUT / "results.json").open("x") as f:
        json.dump(results, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
