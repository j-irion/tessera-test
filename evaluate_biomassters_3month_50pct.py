"""Evaluate the two spring 50% supervised and KD student halves by biomass bin."""
import json
import statistics
from pathlib import Path

import torch
from hydra.utils import instantiate

from biomassters_kd import DATA as MARCH, SEED, Student, fix_seed, student_bands
from evaluate_biomassters_subset_bins import evaluate
from evaluate_biomassters_three_month_bins import configuration
from evaluate_biomassters_three_month_kd_bins import validate_metrics
from evaluate_biomassters_percentile_students_bins import validate_supervised
from run_biomassters_3month_50pct import BUDGETS, DATA, RUN

ROOT = Path.home() / "tessera-test"
REFERENCE = ROOT / "results/biomassters_bin_rmse_01/results.json"
OUTPUT = ROOT / "data/runs/biomassters_3month_50pct_bins_01"
METHODS = ("supervised", "ssl4eo", "dofa", "terramind")


def summarize(results):
    summary = {}
    for method in METHODS:
        items = [results[f"{method}_{budget}"] for budget in BUDGETS]
        scores = [item["raw_five_bin_statistics"]["overall_rmse"] for item in items]
        bins = list(zip(*(item["bin_rmse"] for item in items)))
        summary[method] = {"n": len(items), "overall_mean": statistics.mean(scores), "overall_sample_sd": statistics.stdev(scores),
                           "bin_mean": [statistics.mean(v) for v in bins], "bin_sample_sd": [statistics.stdev(v) for v in bins]}
    return summary


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free")
    if (DATA / "test_Data_list.csv").read_bytes() != (MARCH / "test_Data_list.csv").read_bytes():
        raise ValueError("Test split differs from the original experiment")
    counts = json.loads(REFERENCE.read_text())["bin_counts"]
    stats = json.loads((DATA / "ready.json").read_text())["statistics"]
    cfg = configuration(DATA, stats); test = instantiate(cfg, split="test")
    if len(test) != 2773: raise ValueError("Unexpected test set size")
    entries = []
    for budget, chips in zip(BUDGETS, (3265, 3266)):
        for method in METHODS:
            run = RUN / "students" / f"{method}_{budget}"
            info = json.loads((run / "metrics.json").read_text())
            if method == "supervised": validate_supervised(info, budget, chips)
            else: validate_metrics(info, method, budget, chips)
            if not (run / "student_best.pth").is_file(): raise FileNotFoundError(run / "student_best.pth")
            entries.append((method, budget, chips, run, info))
    OUTPUT.mkdir(parents=True, exist_ok=False); fix_seed(SEED); results = {}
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
        json.dump({"results": results, "summary": summarize(results)}, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
