"""Evaluate signed residuals for spring supervised and teacher-only KD students."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate

from biomassters_kd import DATA, SEED, Student, View, fix_seed, loader, preprocessor, student_bands
from biomassters_teacher_residuals_common import LABELS, ROOT
from evaluate_biomassters_teacher_residuals import batch_statistics, sample_offsets, sample_ranks
from evaluate_biomassters_three_month_bins import configuration, validate_ready
from evaluate_biomassters_three_month_kd_bins import validate_metrics

VIEWS = ROOT / "data/biomassters_3month_01"
OUTPUT = ROOT / "data/runs/biomassters_student_residuals_01"
MODELS = ("supervised", "ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl")


def validate_supervised(info, budget, chips):
    if (info["method"] != "supervised_mse" or info["teacher"] is not None or info["budget"] != budget
            or info["train_chips"] != chips or info["train_observations"] != 3 * chips or info["seed"] != SEED
            or info["training_months"] != [6, 7, 8] or info["evaluation_month"] != 6):
        raise ValueError(f"Unexpected supervised student metadata: {budget}")


def validate_result(totals, seen, expected):
    counts, signed, squared, over, under = totals
    if counts.tolist() != expected["counts"] or seen.tolist() != expected["counts"]:
        raise ValueError("Evaluated reference pixels differ from saved bins")
    if np.any(over + under > counts) or np.any(squared < 0): raise ValueError("Invalid residual statistics")
    overall = math.sqrt(float(squared.sum() / counts.sum()))
    if abs(overall - expected["raw_five_bin_statistics"]["overall_rmse"]) > .0011:
        raise ValueError(f"Overall RMSE differs for student: {overall}")
    if not np.allclose(np.sqrt(squared / counts), expected["bin_rmse"], rtol=0, atol=.0011):
        raise ValueError("Student biomass-bin RMSE differs from saved evaluation")
    return overall


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise RuntimeError("CUDA unavailable or less than 10 GiB free")
    supervised_results = json.loads((ROOT / "results/biomassters_3month_bins_01/results.json").read_text())
    kd_results = json.loads((ROOT / "results/biomassters_3month_kd_bins_01/results.json").read_text())
    cnn_results = json.loads((ROOT / "results/biomassters_spring_cnn_01/results.json").read_text())["evaluation"]
    full_stats = json.loads((VIEWS / "full/ready.json").read_text())["statistics"]
    entries = []
    for budget, chips in (("full", 6531), ("random10", 653)):
        view = VIEWS / budget; validate_ready(json.loads((view / "ready.json").read_text()), chips)
        if (view / "test_Data_list.csv").read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
            raise ValueError(f"Test split differs: {budget}")
        cfg = configuration(view, full_stats); dataset = instantiate(cfg, split="test")
        if len(dataset) != 2773: raise ValueError("Unexpected test set size")
        for model in MODELS:
            cnn = model in ("resnet50", "convnext_xl")
            base = ROOT / ("data/runs/biomassters_spring_cnn_01" if cnn else "data/runs/biomassters_3month_01")
            run = base / "students/students" / f"{model}_{budget}"
            info = json.loads((run / "metrics.json").read_text())
            if model == "supervised": validate_supervised(info, budget, chips)
            else: validate_metrics(info, model, budget, chips)
            checkpoint = run / "student_best.pth"
            if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
            expected = (cnn_results[model][budget]["student"] if cnn else
                        supervised_results[f"{model}_{budget}"] if model == "supervised" else kd_results[f"{model}_{budget}"])
            if expected["training_chips"] != chips or expected["checkpoint_epoch"] != info["best_epoch"]:
                raise ValueError(f"Student checkpoint metadata differs: {model}/{budget}")
            if abs(expected["raw_five_bin_statistics"]["overall_rmse"] - info["test_rmse"]) > .0011:
                raise ValueError(f"Saved student metrics disagree: {model}/{budget}")
            entries.append((budget, model, cfg, dataset, checkpoint, info, expected))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for budget, name, cfg, dataset, checkpoint, info, expected in entries:
        if torch.cuda.mem_get_info()[0] < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free")
        print(f"=== Student residuals: {budget} {name} ===", flush=True)
        fix_seed(SEED); bands = student_bands(cfg); network = Student(len(bands))
        network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        network = network.cuda().eval()
        data = loader(View(dataset, preprocessor(cfg, bands, 224), list(range(len(dataset)))), 8)
        ranks = sample_ranks([int(v) for v in expected["counts"]]); seen = np.zeros(4, dtype=np.int64)
        totals = torch.zeros((5, 4), dtype=torch.float64, device="cuda")
        truths = [[] for _ in LABELS]; residuals = [[] for _ in LABELS]
        with torch.inference_mode():
            for step, (image, target, _) in enumerate(data, 1):
                image = image.cuda(non_blocking=True); target = target.cuda(non_blocking=True)
                ref, err, bins, count, values = batch_statistics(network(image), target); totals += values
                for i, batch_count in enumerate(count.cpu().tolist()):
                    offsets = sample_offsets(ranks[i], int(seen[i]), int(batch_count))
                    if len(offsets):
                        locations = torch.nonzero(bins == i, as_tuple=False).flatten()
                        chosen = locations[torch.as_tensor(offsets, device="cuda", dtype=torch.long)]
                        truths[i].append(ref[chosen].cpu().numpy()); residuals[i].append(err[chosen].float().cpu().numpy())
                    seen[i] += batch_count
                if step % 100 == 0 or step == len(data):
                    print(f"{budget}/{name}: {min(step*8, len(dataset))}/{len(dataset)} observations", flush=True)
        totals = totals.cpu().numpy(); overall = validate_result(totals, seen, expected)
        counts, signed, squared, over, under = totals; samples = {}; bins_out = []
        for i, label in enumerate(LABELS):
            truth, residual = np.concatenate(truths[i]), np.concatenate(residuals[i])
            if len(truth) != len(ranks[i]) or len(residual) != len(truth): raise ValueError("Incomplete residual sample")
            samples[f"truth_{i}"] = truth; samples[f"residual_{i}"] = residual
            n = int(counts[i]); equal = n - int(over[i]) - int(under[i])
            bins_out.append({"bin": label, "count": n, "mean_residual": float(signed[i] / n),
                             "over_count": int(over[i]), "under_count": int(under[i]), "equal_count": equal,
                             "sample_size": len(truth), "sample_residual_quantiles_05_25_50_75_95":
                             [float(x) for x in np.quantile(residual, [.05, .25, .5, .75, .95])]})
            rows.append((name, budget, label, n, float(signed[i] / n), 100*over[i]/n, 100*under[i]/n, 100*equal/n,
                         float(np.median(residual)), len(truth)))
        result = {"scope": "spring", "student": name, "training_budget": budget, "seed": SEED,
                  "residual_definition": "prediction minus reference, Mg/ha", "test_observations": len(dataset),
                  "test_chips": len(dataset.id_list), "overall_rmse": overall,
                  "saved_overall_rmse": expected["raw_five_bin_statistics"]["overall_rmse"],
                  "checkpoint": str(checkpoint), "checkpoint_epoch": info["best_epoch"], "inference_batch_size": 8,
                  "sample": "uniform pixel ranks independently sampled within reference bins; same seed and test ordering",
                  "sample_per_bin_max": 12000, "bins": bins_out}
        dest = OUTPUT / budget; dest.mkdir(exist_ok=True)
        with (dest / f"{name}.npz").open("xb") as f: np.savez_compressed(f, **samples)
        with (dest / f"{name}.json").open("x") as f: json.dump(result, f, indent=2); f.write("\n")
        print(f"Saved {dest / name}: RMSE {overall:.6f}", flush=True)
        del network, data
        torch.cuda.empty_cache()
    with (OUTPUT / "student_bias_summary.csv").open("x", newline="") as f:
        writer = csv.writer(f); writer.writerow(("student", "training_budget", "reference_bin_mg_ha", "pixels",
            "mean_residual_mg_ha", "over_percent", "under_percent", "equal_percent", "sample_median_mg_ha", "sample_size"))
        writer.writerows(rows)
    print(f"Completed all {len(entries)} student residual evaluations: {OUTPUT}", flush=True)


if __name__ == "__main__": main()
