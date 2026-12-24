"""Evaluate subset-trained teachers and the median-90 supervised student by biomass bin."""
import json
import re
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import DATA, PANGAEA, SEED, SPECS, Student, View, configurations, fix_seed, loader, preprocessor, student_bands
from evaluate_biomassters_bins import bin_sums, result_for
from summarize_biomassters_bins import four_bins

ROOT = Path.home() / "tessera-test"
OUTPUT = ROOT / "data/runs/biomassters_subset_bin_rmse_01"
REFERENCE = ROOT / "results/biomassters_bin_rmse_01/results.json"


def read_test_rmse(log):
    matches = re.findall(r"\[test\] ------- MSE and RMSE --------.*?\bRMSE\s+([0-9.]+)", log, re.DOTALL)
    if not matches:
        raise ValueError("Missing completed teacher test RMSE")
    return float(matches[-1])


def evaluate(model, test, cfg, bands, expected, teacher, reference_counts, name, input_size=224):
    model = model.cuda().eval()
    counts = torch.zeros(5, device="cuda", dtype=torch.int64)
    errors = torch.zeros(5, device="cuda", dtype=torch.float64)
    batch_size = 4 if teacher else 8
    data = loader(View(test, preprocessor(cfg, bands, input_size), list(range(len(test)))), batch_size)
    with torch.inference_mode():
        for i, (image, target, _) in enumerate(data, 1):
            image = image.cuda(non_blocking=True); target = target.cuda(non_blocking=True)
            pred = model({"optical": image.unsqueeze(2)}, output_shape=(256, 256))[:, 0] if teacher else model(image)
            n, sse = bin_sums(pred, target); counts += n; errors += sse
            if i % 100 == 0 or i == len(data):
                print(f"{name}: {min(i*batch_size, len(test))}/{len(test)} test chips", flush=True)
    if counts.cpu().tolist() != reference_counts:
        raise ValueError(f"Reference-pixel counts differ: {name}")
    raw = result_for(counts, errors, expected)
    merged_counts, rmse = four_bins(raw["counts"], raw["squared_error_sums"])
    return {"counts": merged_counts, "bin_rmse": rmse, "raw_five_bin_statistics": raw}


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free")
    reference_counts = json.loads(REFERENCE.read_text())["bin_counts"]
    OUTPUT.mkdir(parents=True, exist_ok=False)
    results = {}
    fix_seed(SEED)
    for subset, chips, folder, data_folder, teachers in (
        ("median90", 668, "biomassters_median90_teachers_01", "biomassters_median90_train_01", ("dofa", "terramind")),
        ("random10", 653, "biomassters_random10_teachers_01", "biomassters_random10_teacher_train_01", ("ssl4eo", "dofa", "terramind")),
    ):
        view = ROOT / "data" / data_folder
        if (view / "test_Data_list.csv").read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
            raise ValueError(f"Test split differs: {subset}")
        ready = json.loads((view / "ready.json").read_text())
        if ready["splits"] != {"train": chips, "val": 1640, "test": 2773}:
            raise ValueError(f"Unexpected splits: {subset}")
        cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
        cfg.root_path = str(view); cfg.multi_temporal = 1; cfg.temp = 6
        cfg.data_mean.optical = ready["statistics"]["mean"]; cfg.data_std.optical = ready["statistics"]["std"]
        test = instantiate(cfg, split="test")
        if len(test) != 2773: raise ValueError("Unexpected test set size")
        for name in teachers:
            run = ROOT / "data/runs" / folder / name
            checkpoints = list(run.rglob("checkpoint__best.pth"))
            if len(checkpoints) != 1: raise ValueError(f"Expected one best checkpoint: {run}")
            enc_name, _, _, bands = SPECS[name]
            encoder = OmegaConf.load(PANGAEA / "configs/encoder" / (enc_name + ".yaml")); encoder.input_bands = {"optical": bands}
            model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(encoder), finetune=True)
            checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
            model.load_state_dict(checkpoint["model"], strict=True); epoch = int(checkpoint["epoch"]); del checkpoint
            key = f"{name}_{subset}"
            result = evaluate(model, test, cfg, bands, read_test_rmse((run / "launcher.log").read_text(errors="replace")), True, reference_counts, key)
            result.update({"checkpoint": str(checkpoints[0]), "checkpoint_epoch": epoch, "training_chips": chips,
                           "normalization": "subset training imagery"})
            results[key] = result
            with (OUTPUT / f"{key}.json").open("x") as f:
                json.dump(result, f, indent=2); f.write("\n")
            del model
            torch.cuda.empty_cache()
    cfg = configurations(); test = instantiate(cfg, split="test")
    if len(test) != 2773: raise ValueError("Unexpected test set size")
    run = ROOT / "data/runs/biomassters_median90_supervised_student_01/students/supervised_median90"
    info = json.loads((run / "metrics.json").read_text())
    if info["teacher"] is not None or info["budget"] != "median90" or info["train_chips"] != 668 or info["seed"] != SEED:
        raise ValueError("Unexpected supervised student metadata")
    model = Student(len(student_bands(cfg)))
    model.load_state_dict(torch.load(run / "student_best.pth", map_location="cpu", weights_only=True), strict=True)
    result = evaluate(model, test, cfg, student_bands(cfg), float(info["test_rmse"]), False, reference_counts, "supervised_median90")
    result.update({"checkpoint": str(run / "student_best.pth"), "checkpoint_epoch": info["best_epoch"], "training_chips": 668,
                   "normalization": "full training imagery, matching random-subset students"})
    results["supervised_median90"] = result
    with (OUTPUT / "results.json").open("x") as f:
        json.dump(results, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
