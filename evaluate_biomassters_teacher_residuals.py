"""Evaluate signed biomass residuals for saved spring and annual teachers."""
import argparse
import json
import math
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from biomassters_kd import DATA, PANGAEA, SEED, SPECS, View, encoder_config_path, fix_seed, loader, preprocessor
from biomassters_teacher_residuals_common import LABELS, MODELS, OUTPUT, ROOT
from evaluate_biomassters_subset_bins import read_test_rmse
from evaluate_biomassters_three_month_bins import configuration, validate_ready
from evaluate_biomassters_year_seasons import SEASONS, config as seasonal_config

SPRING = ROOT / "data/biomassters_3month_01"
SAMPLE_SIZE = 12000


def sample_ranks(counts, n=SAMPLE_SIZE, seed=SEED):
    if len(counts) != 4 or any(type(c) is not int or c <= 0 for c in counts) or n <= 0:
        raise ValueError("Invalid bin counts or sample size")
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(count, size=min(n, count), replace=False, shuffle=False)) for count in counts]


def sample_offsets(ranks, seen, batch_count):
    lo = int(np.searchsorted(ranks, seen, side="left"))
    hi = int(np.searchsorted(ranks, seen + batch_count, side="left"))
    return ranks[lo:hi] - seen


def batch_statistics(prediction, target):
    if prediction.shape != target.shape or not torch.isfinite(prediction).all() or not torch.isfinite(target).all() or torch.any(target < 0):
        raise ValueError("Invalid predicted or reference biomass")
    ref = target.reshape(-1); err = prediction.reshape(-1).double() - ref.double()
    bins = torch.bucketize(ref, torch.tensor([100., 200., 300.], device=target.device), right=True)
    count = torch.bincount(bins, minlength=4)
    values = torch.stack((count, torch.bincount(bins, weights=err, minlength=4),
                          torch.bincount(bins, weights=err.square(), minlength=4),
                          torch.bincount(bins[err > 0], minlength=4),
                          torch.bincount(bins[err < 0], minlength=4)))
    return ref, err, bins, count, values


def load_spec(scope, model, budget):
    if scope == "spring":
        if model not in MODELS or budget not in ("full", "random10"): raise ValueError("Invalid spring model/budget")
        view = SPRING / budget; ready = json.loads((view / "ready.json").read_text())
        validate_ready(ready, 6531 if budget == "full" else 653)
        if (view / "test_Data_list.csv").read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
            raise ValueError("Spring test split differs from original")
        cfg = configuration(view, ready["statistics"]); dataset = instantiate(cfg, split="test")
        if len(dataset) != 2773: raise ValueError("Unexpected spring test size")
        if model in ("resnet50", "convnext_xl"):
            r = ROOT / "data/runs/biomassters_spring_cnn_01"
            run = r / "teachers" / budget / model / model
            expected = json.loads((r / "evaluation/teacher" / f"{model}_{budget}.json").read_text())
        else:
            run = ROOT / "data/runs/biomassters_3month_01/teachers" / budget / model
            expected = json.loads((ROOT / "results/biomassters_3month_bins_01/results.json").read_text())[f"{model}_{budget}"]
        counts = expected["counts"]; rmse = expected["raw_five_bin_statistics"]["overall_rmse"]
        return cfg, dataset, run, counts, rmse
    if scope != "annual" or budget != "full" or model not in ("terramind", "ssl4eo", "dofa"):
        raise ValueError("Invalid annual model/budget")
    cfg = seasonal_config("spring"); cfg.months = list(range(12)); dataset = instantiate(cfg, split="test")
    if len(dataset.id_list) != 2773 or len(dataset) != 30072: raise ValueError("Unexpected annual test observations")
    if model == "terramind":
        run = ROOT / "data/runs/biomassters_year_seasons_01/teacher/terramind"
        seasonal = json.loads((ROOT / "results/biomassters_year_seasons_eval_01/results.json").read_text())["results"]
        seasons = [seasonal[f"teacher_{s}"] for s in SEASONS]
        counts = [sum(x["counts"][i] for x in seasons) for i in range(4)]
        squared = sum(sum(x["raw_five_bin_squared_errors"]) for x in seasons)
        rmse = math.sqrt(squared / sum(counts))
    else:
        base = ROOT / "data/runs/biomassters_year_teachers_siena_batch8_01"
        run = base / model / model
        evaluated = json.loads((base / "evaluation" / f"{model}.json").read_text())
        counts = [sum(x["counts"][i] for x in evaluated["seasons"].values()) for i in range(4)]
        rmse = evaluated["overall_pixel_rmse"]
    return cfg, dataset, run, counts, rmse


def make_loader(view, concurrent):
    if concurrent:
        return DataLoader(view, batch_size=4, shuffle=False, num_workers=1, pin_memory=True,
                          generator=torch.Generator().manual_seed(SEED))
    return loader(view, 4)


def evaluate_teacher(scope, model_name, budget, concurrent=False, spec=None, output_root=None, min_free_gib=None):
    min_free = min_free_gib if min_free_gib is not None else (28 if concurrent else 40)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < min_free * 1024**3:
        raise RuntimeError(f"CUDA unavailable or less than {min_free} GiB free")
    if concurrent:
        torch.cuda.set_per_process_memory_fraction(.20)
    dest = (OUTPUT if output_root is None else output_root) / scope / budget
    sample_path = dest / f"{model_name}.npz"; stats_path = dest / f"{model_name}.json"
    if sample_path.exists() or stats_path.exists(): raise FileExistsError(f"Refusing to overwrite {dest / model_name}")
    cfg, dataset, run, expected_counts, expected_rmse = (load_spec(scope, model_name, budget) if spec is None else spec)
    expected_counts = [int(x) for x in expected_counts]; ranks = sample_ranks(expected_counts)
    checkpoints = list(run.rglob("checkpoint__best.pth"))
    if len(checkpoints) != 1: raise ValueError(f"Expected one best checkpoint: {run}")
    enc_name, _, _, bands = SPECS[model_name]
    enc = OmegaConf.load(encoder_config_path(enc_name)); enc.input_bands = {"optical": bands}
    network = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(enc), finetune=True)
    state = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
    network.load_state_dict(state["model"], strict=True); epoch = int(state["epoch"]); del state
    fix_seed(SEED); network = network.cuda().eval()
    data = make_loader(View(dataset, preprocessor(cfg, bands, int(enc.input_size)), list(range(len(dataset)))), concurrent)
    totals = torch.zeros((5, 4), dtype=torch.float64, device="cuda")
    seen = np.zeros(4, dtype=np.int64); truths = [[] for _ in LABELS]; residuals = [[] for _ in LABELS]
    with torch.inference_mode():
        for step, (image, target, _) in enumerate(data, 1):
            image = image.cuda(non_blocking=True); target = target.cuda(non_blocking=True)
            pred = network({"optical": image.unsqueeze(2)}, output_shape=(256, 256))[:, 0]
            ref, err, bins, count, values = batch_statistics(pred, target)
            totals += values
            for i, batch_count in enumerate(count.cpu().tolist()):
                offsets = sample_offsets(ranks[i], int(seen[i]), int(batch_count))
                if len(offsets):
                    locations = torch.nonzero(bins == i, as_tuple=False).flatten()
                    chosen = locations[torch.as_tensor(offsets, device="cuda", dtype=torch.long)]
                    truths[i].append(ref[chosen].cpu().numpy()); residuals[i].append(err[chosen].float().cpu().numpy())
                seen[i] += batch_count
            if step % 200 == 0 or step == len(data):
                print(f"{scope}/{budget}/{model_name}: {min(step*data.batch_size, len(dataset))}/{len(dataset)} observations", flush=True)
    counts, signed, squared, over, under = totals.cpu().numpy()
    if [int(v) for v in counts] != expected_counts or seen.tolist() != expected_counts:
        raise ValueError("Evaluated reference pixels differ from the saved test bins")
    overall = math.sqrt(float(squared.sum() / counts.sum()))
    if expected_rmse is not None and abs(overall - expected_rmse) > .0011: raise ValueError(f"Overall RMSE differs: {overall} versus {expected_rmse}")
    samples = {}; bins_out = []
    for i, label in enumerate(LABELS):
        truth = np.concatenate(truths[i]); residual = np.concatenate(residuals[i])
        if len(truth) != len(ranks[i]) or len(residual) != len(truth): raise ValueError("Incomplete residual sample")
        samples[f"truth_{i}"] = truth; samples[f"residual_{i}"] = residual
        bins_out.append({"bin": label, "count": int(counts[i]), "mean_residual": float(signed[i] / counts[i]),
                         "over_count": int(over[i]), "under_count": int(under[i]),
                         "equal_count": int(counts[i] - over[i] - under[i]),
                         "sample_size": len(truth), "sample_residual_quantiles_05_25_50_75_95":
                         [float(x) for x in np.quantile(residual, [.05, .25, .50, .75, .95])]})
    result = {"scope": scope, "training_budget": budget, "teacher": model_name, "seed": SEED,
              "residual_definition": "prediction minus reference, Mg/ha", "test_observations": len(dataset),
              "test_chips": len(dataset.id_list), "overall_rmse": overall, "saved_overall_rmse": expected_rmse,
              "checkpoint": str(checkpoints[0]), "checkpoint_epoch": epoch,
              "concurrent_gpu_sharing": concurrent, "inference_batch_size": data.batch_size,
              "sample": "uniform pixel ranks independently sampled within reference bins; same seed and test ordering",
              "sample_per_bin_max": SAMPLE_SIZE, "bins": bins_out}
    dest.mkdir(parents=True, exist_ok=True)
    with sample_path.open("xb") as f: np.savez_compressed(f, **samples)
    with stats_path.open("x") as f: json.dump(result, f, indent=2); f.write("\n")
    print(f"Saved {stats_path} and {sample_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("scope", choices=("spring", "annual")); parser.add_argument("model", choices=MODELS)
    parser.add_argument("budget", choices=("full", "random10")); parser.add_argument("--concurrent", action="store_true")
    args = parser.parse_args(); evaluate_teacher(args.scope, args.model, args.budget, args.concurrent)


if __name__ == "__main__": main()
