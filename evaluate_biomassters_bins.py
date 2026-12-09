"""Evaluate saved BioMassters teachers and students by reference-pixel biomass bin."""
import json
import math
import re
import statistics
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import DATA, PANGAEA, RUN, SEED, SPECS, TEACHERS, Student, View, configurations, fix_seed, loader, preprocessor, student_bands

OUTPUT = Path.home() / "tessera-test/data/runs/biomassters_bin_rmse_01"
LABELS = ("0_to_below_100", "100_to_below_200", "200_to_below_300", "300_to_below_400", "400_plus")
METHODS = ("supervised", "ssl4eo", "dofa", "terramind")


def bin_sums(prediction, target):
    if prediction.shape != target.shape or not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Invalid prediction or reference")
    if torch.any(target < 0):
        raise ValueError("Negative reference biomass is outside the 0+ bins")
    bins = torch.bucketize(target.reshape(-1), torch.tensor([100., 200., 300., 400.], device=target.device), right=True)
    error = prediction.reshape(-1).double() - target.reshape(-1).double()
    return torch.bincount(bins, minlength=5), torch.bincount(bins, weights=error.square(), minlength=5)


def result_for(counts, errors, expected_rmse):
    n = counts.cpu().tolist(); sums = errors.cpu().tolist()
    if any(v == 0 for v in n):
        raise ValueError("One or more biomass bins contain no labels")
    overall = math.sqrt(sum(sums) / sum(n))
    if abs(overall - expected_rmse) > .0011:
        raise ValueError(f"Recomputed overall RMSE {overall:.6f} does not match saved {expected_rmse:.6f}")
    return {"counts": n, "squared_error_sums": sums, "bin_rmse": [math.sqrt(s / c) for s, c in zip(sums, n)],
            "overall_rmse": overall, "saved_overall_rmse": expected_rmse}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    fix_seed(SEED)
    plan = json.loads((RUN / "replication_plan.json").read_text())
    budgets = ["full"] + plan["random50_partition"] + plan["random10_partition"]
    if len(budgets) != 13 or len(set(budgets)) != 13:
        raise ValueError("Unexpected subset plan")
    cfg = configurations(); test = instantiate(cfg, split="test")
    if len(test) != 2773:
        raise ValueError("Unexpected March test split size")
    device = torch.device("cuda")
    models = {}; expected = {}
    for method in METHODS:
        for budget in budgets:
            name = f"{method}_{budget}"; run = RUN / "students" / name
            info = json.loads((run / "metrics.json").read_text())
            if info["budget"] != budget or info["seed"] != SEED or info["epochs"] != 50:
                raise ValueError(f"Unexpected experiment metadata: {name}")
            model = Student(len(student_bands(cfg)))
            model.load_state_dict(torch.load(run / "student_best.pth", map_location="cpu", weights_only=True), strict=True)
            models[name] = model.to(device).eval()
            expected[name] = float(info["test_rmse"])
    if len(models) != 52:
        raise ValueError("Expected 52 student models")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    counts = torch.zeros(5, device=device, dtype=torch.int64)
    errors = {name: torch.zeros(5, device=device, dtype=torch.float64) for name in models}
    test_loader = loader(View(test, preprocessor(cfg, student_bands(cfg)), list(range(len(test)))), 8)
    with torch.inference_mode():
        for batch, (image, target, _) in enumerate(test_loader, 1):
            image = image.to(device, non_blocking=True); target = target.to(device, non_blocking=True)
            if not torch.isfinite(target).all() or torch.any(target < 0):
                raise ValueError("Invalid test biomass reference")
            index = torch.bucketize(target.reshape(-1), torch.tensor([100., 200., 300., 400.], device=device), right=True)
            counts += torch.bincount(index, minlength=5)
            reference = target.reshape(-1).double()
            for name, model in models.items():
                pred = model(image).reshape(-1).double()
                if not torch.isfinite(pred).all(): raise ValueError(f"Non-finite prediction: {name}")
                errors[name] += torch.bincount(index, weights=(pred-reference).square(), minlength=5)
            if batch % 20 == 0 or batch == len(test_loader):
                print(f"Students: {min(batch*8, len(test))}/{len(test)} test chips", flush=True)
    student = {name: result_for(counts, errors[name], expected[name]) for name in models}
    print("All 52 student overall RMSE values match saved test metrics", flush=True)
    del models, errors
    torch.cuda.empty_cache()
    teachers = {}
    for name in ("ssl4eo", "dofa", "terramind"):
        enc_name, _, _, bands = SPECS[name]
        encoder_cfg = OmegaConf.load(PANGAEA / "configs/encoder" / (enc_name + ".yaml")); encoder_cfg.input_bands = {"optical": bands}
        enc = instantiate(encoder_cfg)
        model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=enc, finetune=True)
        paths = list((TEACHERS / name).rglob("checkpoint__best.pth"))
        if len(paths) != 1: raise ValueError(f"Expected one best checkpoint for {name}")
        checkpoint = torch.load(paths[0], map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(checkpoint["model"], strict=True); epoch = int(checkpoint["epoch"]); del checkpoint
        model = model.to(device).eval()
        teacher_counts = torch.zeros_like(counts); teacher_errors = torch.zeros(5, device=device, dtype=torch.float64)
        test_loader = loader(View(test, preprocessor(cfg, bands), list(range(len(test)))), 4)
        with torch.inference_mode():
            for batch, (image, target, _) in enumerate(test_loader, 1):
                image, target = image.to(device, non_blocking=True), target.to(device, non_blocking=True)
                pred = model({"optical": image.unsqueeze(2)}, output_shape=(256, 256))[:, 0]
                n, s = bin_sums(pred, target); teacher_counts += n; teacher_errors += s
                if batch % 100 == 0 or batch == len(test_loader):
                    print(f"{name} teacher: {min(batch*4, len(test))}/{len(test)} test chips", flush=True)
        if not torch.equal(counts, teacher_counts): raise ValueError(f"Test bin counts differ for {name}")
        log = (TEACHERS / name / "launcher.log").read_text(errors="replace")
        matches = re.findall(r"\[test\] ------- MSE and RMSE --------.*?\bRMSE\s+([0-9.]+)", log, re.DOTALL)
        if not matches: raise ValueError(f"Could not find saved teacher test RMSE: {name}")
        teachers[name] = result_for(teacher_counts, teacher_errors, float(matches[-1]))
        teachers[name]["checkpoint_epoch"] = epoch
        print(f"{name} teacher overall RMSE matches saved test metric", flush=True)
        del model, enc
        torch.cuda.empty_cache()
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for group, names in (("full", ["full"]), ("random50", plan["random50_partition"]), ("random10", plan["random10_partition"])):
            columns = list(zip(*(student[f"{method}_{budget}"]["bin_rmse"] for budget in names)))
            summary[method][group] = {"n": len(names), "mean": [statistics.mean(v) for v in columns],
                "sample_sd": [statistics.stdev(v) for v in columns] if len(names) > 1 else None}
    result = {"bins": list(LABELS), "boundaries_mg_ha": [0, 100, 200, 300, 400],
              "bin_counts": counts.cpu().tolist(), "test_chips": len(test), "students": student,
              "teachers_regularized": teachers, "student_summary": summary}
    with (OUTPUT / "results.json").open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
