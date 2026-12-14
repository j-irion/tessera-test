"""Evaluate three-month percentile-selected students by March biomass bin."""
import json
from pathlib import Path

import torch
from hydra.utils import instantiate

from biomassters_kd import DATA, SEED, Student, fix_seed, student_bands
from evaluate_biomassters_subset_bins import evaluate
from evaluate_biomassters_three_month_bins import configuration
from evaluate_biomassters_three_month_kd_bins import validate_metrics
from prepare_biomassters_percentile_students import OUTPUT as EXPERIMENT, RULES

ROOT = Path.home() / "tessera-test"
VIEW = ROOT / "data/biomassters_3month_01/full"
REFERENCE = ROOT / "results/biomassters_bin_rmse_01/results.json"
OUTPUT = ROOT / "data/runs/biomassters_3month_percentile_bins_01"


def validate_supervised(info, budget, chips):
    if (info["method"] != "supervised_mse" or info["teacher"] is not None or info["budget"] != budget
            or info["train_chips"] != chips or info["train_observations"] != 3 * chips or info["seed"] != SEED
            or info["training_months"] != [6, 7, 8] or info["evaluation_month"] != 6):
        raise ValueError(f"Unexpected supervised student metadata: {budget}")


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free")
    if (VIEW / "test_Data_list.csv").read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
        raise ValueError("Test split differs from the original experiment")
    counts = json.loads(REFERENCE.read_text())["bin_counts"]
    stats = json.loads((VIEW / "ready.json").read_text())["statistics"]
    cfg = configuration(VIEW, stats); test = instantiate(cfg, split="test")
    if len(test) != 2773: raise ValueError("Unexpected test set size")
    entries = []
    for budget, (_, _, chips) in RULES.items():
        for method in ("supervised", "ssl4eo", "dofa", "terramind"):
            run = EXPERIMENT / "students" / f"{method}_{budget}"
            info = json.loads((run / "metrics.json").read_text())
            if method == "supervised": validate_supervised(info, budget, chips)
            else: validate_metrics(info, method, budget, chips)
            if not (run / "student_best.pth").is_file(): raise FileNotFoundError(run / "student_best.pth")
            entries.append((method, budget, chips, run, info))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    results = {}; fix_seed(SEED)
    for method, budget, chips, run, info in entries:
        model = Student(len(student_bands(cfg)))
        model.load_state_dict(torch.load(run / "student_best.pth", map_location="cpu", weights_only=True), strict=True)
        key = f"{method}_{budget}"
        result = evaluate(model, test, cfg, student_bands(cfg), float(info["test_rmse"]), False, counts, key)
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
