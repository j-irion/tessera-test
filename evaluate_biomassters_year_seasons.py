"""Evaluate the annual teacher and seasonal students on common held-out chips."""
import json
import math
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import PANGAEA, SEED, SPECS, Student, View, fix_seed, loader, preprocessor, student_bands
from biomassters_year_seasons import SEASONS
from evaluate_biomassters_bins import bin_sums
from evaluate_biomassters_subset_bins import read_test_rmse
from summarize_biomassters_bins import four_bins

ROOT = Path.home() / "tessera-test"
DATA = ROOT / "data/biomassters_year_seasons_01"
RUN = ROOT / "data/runs/biomassters_year_seasons_01"
OUTPUT = ROOT / "data/runs/biomassters_year_seasons_eval_01"


def summarize_errors(counts, squared_errors, chip_squared_errors, chip_observations):
    if len(chip_squared_errors) != len(chip_observations) or any(n <= 0 for n in chip_observations):
        raise ValueError("Every common chip must have a seasonal observation")
    if sum(counts) != sum(chip_observations) * 256 * 256:
        raise ValueError("Seasonal pixel and chip counts differ")
    if not math.isclose(sum(squared_errors), sum(chip_squared_errors), rel_tol=1e-10, abs_tol=1e-6):
        raise ValueError("Seasonal bin and chip squared errors differ")
    n, bins = four_bins(counts, squared_errors)
    chip_mse = [s / (k * 256 * 256) for s, k in zip(chip_squared_errors, chip_observations)]
    return {"counts": n, "bin_rmse": bins,
            "pooled_pixel_rmse": math.sqrt(sum(squared_errors) / sum(counts)),
            "equal_chip_rmse": math.sqrt(sum(chip_mse) / len(chip_mse)),
            "mean_chip_rmse": sum(math.sqrt(v) for v in chip_mse) / len(chip_mse),
            "chip_count": len(chip_mse), "observations": sum(chip_observations),
            "raw_five_bin_counts": counts, "raw_five_bin_squared_errors": squared_errors}


def config(season):
    ready = json.loads((DATA / "students/ready.json").read_text())
    cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
    cfg._target_ = "biomassters_year_seasons.AnnualBioMassters"
    cfg.root_path = str(DATA / "students"); cfg.multi_temporal = 1; cfg.temp = 6
    cfg.months = list(SEASONS[season])
    cfg.data_mean.optical = ready["statistics"]["mean"]; cfg.data_std.optical = ready["statistics"]["std"]
    return cfg


def evaluate(model, dataset, cfg, bands, teacher, name, input_size=224, batch_size=None):
    batch = batch_size if batch_size is not None else (4 if teacher else 8)
    data = loader(View(dataset, preprocessor(cfg, bands, input_size), list(range(len(dataset)))), batch)
    model = model.cuda().eval()
    counts = torch.zeros(5, device="cuda", dtype=torch.int64); errors = torch.zeros(5, device="cuda", dtype=torch.float64)
    chip_error = torch.zeros(len(dataset.id_list), device="cuda", dtype=torch.float64)
    chip_n = torch.zeros(len(dataset.id_list), device="cuda", dtype=torch.int64)
    with torch.inference_mode():
        for step, (image, target, indices) in enumerate(data, 1):
            image = image.cuda(non_blocking=True); target = target.cuda(non_blocking=True)
            pred = model({"optical": image.unsqueeze(2)}, output_shape=(256, 256))[:, 0] if teacher else model(image)
            n, sse = bin_sums(pred, target); counts += n; errors += sse
            chip_idx = torch.tensor([dataset.observations[int(i)][0] for i in indices], device="cuda", dtype=torch.int64)
            residual = (pred.double() - target.double()).square().flatten(1).sum(dim=1)
            chip_error += torch.bincount(chip_idx, weights=residual, minlength=len(chip_error))
            chip_n += torch.bincount(chip_idx, minlength=len(chip_n))
            if step % 200 == 0 or step == len(data):
                print(f"{name}: {min(step*batch, len(dataset))}/{len(dataset)} test observations", flush=True)
    return summarize_errors(counts.cpu().tolist(), errors.cpu().tolist(), chip_error.cpu().tolist(), chip_n.cpu().tolist())


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free")
    if (DATA / "teacher/test_Data_list.csv").read_bytes() != (DATA / "students/test_Data_list.csv").read_bytes():
        raise ValueError("Annual and common-season test chips differ")
    teacher_run = RUN / "teacher/terramind"; checkpoints = list(teacher_run.rglob("checkpoint__best.pth"))
    if len(checkpoints) != 1: raise ValueError("Expected one annual TerraMind checkpoint")
    entries = {}
    for season in SEASONS:
        for method in ("supervised", "terramind"):
            path = RUN / "students/students" / f"{method}_{season}"
            info = json.loads((path / "metrics.json").read_text())
            if (info["seed"] != SEED or info["season"] != season or info["training_months"] != list(SEASONS[season])
                    or info["teacher"] != (None if method == "supervised" else "terramind")):
                raise ValueError(f"Invalid seasonal metadata: {method}_{season}")
            if not (path / "student_best.pth").is_file(): raise FileNotFoundError(path / "student_best.pth")
            entries[(method, season)] = (path, info)
    OUTPUT.mkdir(parents=True, exist_ok=False); fix_seed(SEED)
    enc_name, _, _, bands = SPECS["terramind"]
    enc = OmegaConf.load(PANGAEA / "configs/encoder" / (enc_name + ".yaml")); enc.input_bands = {"optical": bands}
    teacher = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(enc), finetune=True)
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
    teacher.load_state_dict(checkpoint["model"], strict=True); teacher_epoch = int(checkpoint["epoch"]); del checkpoint
    results = {}; teacher_sse = 0.; teacher_pixels = 0
    for season in SEASONS:
        cfg = config(season); test = instantiate(cfg, split="test")
        ready = json.loads((DATA / "students/ready.json").read_text())
        if len(test.id_list) != ready["splits"]["test"] or len({i for i, _ in test.observations}) != len(test.id_list):
            raise ValueError(f"Common test chip membership differs: {season}")
        key = f"teacher_{season}"; item = evaluate(teacher, test, cfg, bands, True, key)
        item.update({"checkpoint": str(checkpoints[0]), "checkpoint_epoch": teacher_epoch})
        teacher_sse += sum(item["raw_five_bin_squared_errors"]); teacher_pixels += sum(item["raw_five_bin_counts"])
        results[key] = item
        for method in ("supervised", "terramind"):
            path, info = entries[(method, season)]
            student = Student(len(student_bands(cfg)))
            student.load_state_dict(torch.load(path / "student_best.pth", map_location="cpu", weights_only=True), strict=True)
            key = f"{method}_{season}"; out = evaluate(student, test, cfg, student_bands(cfg), False, key)
            if out["counts"] != item["counts"] or out["observations"] != item["observations"]:
                raise ValueError(f"Seasonal teacher/student test pixels differ: {key}")
            if abs(out["pooled_pixel_rmse"] - float(info["test_rmse"])) > .0011:
                raise ValueError(f"Saved student test RMSE differs: {key}")
            out.update({"checkpoint": str(path / "student_best.pth"), "checkpoint_epoch": info["best_epoch"]})
            results[key] = out
            del student
            torch.cuda.empty_cache()
    expected = read_test_rmse((teacher_run / "launcher.log").read_text(errors="replace"))
    if abs(math.sqrt(teacher_sse / teacher_pixels) - expected) > .0011:
        raise ValueError("Seasonal aggregate does not match annual teacher test RMSE")
    with (OUTPUT / "results.json").open("x") as f:
        json.dump({"season_months": SEASONS, "evaluation": "all available observations, common test chips",
                   "results": results}, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
