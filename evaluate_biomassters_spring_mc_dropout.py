"""Evaluate head-only Monte Carlo dropout for the saved spring teachers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import DATA, PANGAEA, SEED, SPECS, TEACHERS, View, configurations, encoder_config_path, fix_seed, loader, preprocessor
from biomassters_teacher_residuals_common import LABELS, MODELS, ROOT
from evaluate_biomassters_teacher_residuals import batch_statistics, load_spec, sample_offsets, sample_ranks
from evaluate_biomassters_year_seasons import config as annual_config

OUTPUT = ROOT / "data/runs/biomassters_spring_mc_dropout_01"
TEMPORAL_OUTPUT = ROOT / "data/runs/biomassters_temporal_mc_dropout_01"
PASSES = 30
TEMPORAL_MODELS = ("ssl4eo", "dofa", "terramind")


def head(network, features, size):
    return F.interpolate(torch.relu(network.conv_reg(network.dropout(features))), size=size, mode="bilinear")[:, 0]


def mc_head(network, features, size, passes=PASSES):
    if passes < 2: raise ValueError("At least two dropout passes are required")
    mean = m2 = None
    for n in range(1, passes + 1):
        value = head(network, features, size)
        if mean is None:
            mean = value; m2 = torch.zeros_like(value)
        else:
            delta = value - mean; mean = mean + delta / n; m2 = m2 + delta * (value - mean)
    return mean, (m2 / (passes - 1)).clamp_min(0).sqrt()


def summarize(values):
    count, det_sse, mc_sse, abs_sum, std_sum, std_sq_sum, abs_sq_sum, std_abs_sum = [float(x) for x in values]
    if count <= 0 or min(det_sse, mc_sse, abs_sum, std_sum, std_sq_sum, abs_sq_sum, std_abs_sum) < 0:
        raise ValueError("Invalid uncertainty totals")
    variance_std = max(0., std_sq_sum - std_sum**2 / count)
    variance_error = max(0., abs_sq_sum - abs_sum**2 / count)
    denom = math.sqrt(variance_std * variance_error)
    correlation = (std_abs_sum - std_sum * abs_sum / count) / denom if denom > 0 else None
    if correlation is not None and abs(correlation) > 1.000001: raise ValueError("Invalid uncertainty/error correlation")
    return {"pixels": int(count), "deterministic_rmse": math.sqrt(det_sse / count),
            "mc_mean_rmse": math.sqrt(mc_sse / count), "mc_mean_mae": abs_sum / count,
            "mean_dropout_std": std_sum / count, "std_abs_error_pearson_r": correlation}


def temporal_spec(scope, model, budget):
    if scope not in ("one_month", "annual_march", "annual_year") or model not in TEMPORAL_MODELS:
        raise ValueError("Invalid temporal teacher scope or model")
    if budget not in ("full", "random10") or (scope != "one_month" and budget != "full"):
        raise ValueError("Annual teachers use the full training budget only")
    if scope == "annual_year":
        return load_spec("annual", model, budget)
    if scope == "annual_march":
        _, _, run_dir, _, _ = load_spec("annual", model, "full")
        annual = annual_config("spring"); cfg = configurations()
        cfg.data_mean.optical = annual.data_mean.optical; cfg.data_std.optical = annual.data_std.optical
        annual_test = ROOT / "data/biomassters_year_seasons_01/students/test_Data_list.csv"
        if annual_test.read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
            raise ValueError("Annual and March test chip lists differ")
        reference = json.loads((ROOT / "results/biomassters_bin_rmse_01/results.json").read_text())["bin_counts"]
        expected_counts = reference[:3] + [reference[3] + reference[4]]
        expected_rmse = None
    elif budget == "full":
        cfg = configurations(); run_dir = TEACHERS / model
        reference = json.loads((ROOT / "results/biomassters_bin_rmse_01/results.json").read_text())["teachers_regularized"][model]
        expected_counts = reference["counts"][:3] + [sum(reference["counts"][3:])]
        expected_rmse = reference["overall_rmse"]
    else:
        view = ROOT / "data/biomassters_random10_teacher_train_01"
        ready = json.loads((view / "ready.json").read_text())
        if ready["splits"] != {"train": 653, "val": 1640, "test": 2773}:
            raise ValueError("Unexpected one-month 10% training split")
        if (view / "test_Data_list.csv").read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
            raise ValueError("One-month test chip lists differ")
        cfg = configurations(); cfg.root_path = str(view)
        cfg.data_mean.optical = ready["statistics"]["mean"]; cfg.data_std.optical = ready["statistics"]["std"]
        run_dir = ROOT / "data/runs/biomassters_random10_teachers_01" / model
        reference = json.loads((ROOT / "results/biomassters_subset_bin_rmse_01/results.json").read_text())[f"{model}_random10"]
        expected_counts = reference["counts"]; expected_rmse = reference["raw_five_bin_statistics"]["overall_rmse"]
    dataset = instantiate(cfg, split="test")
    if len(dataset) != 2773: raise ValueError("Unexpected matched March test size")
    return cfg, dataset, run_dir, expected_counts, expected_rmse


def run(model_name, budget, pilot=False, scope="spring", spec=None, output_root=None, min_free_gib=35):
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < min_free_gib * 1024**3:
        raise RuntimeError(f"CUDA unavailable or less than {min_free_gib} GiB free")
    if output_root is None:
        output_root = OUTPUT if scope == "spring" else TEMPORAL_OUTPUT / scope
    dest = output_root / ("pilot" if pilot else budget)
    stem = f"{budget}_{model_name}" if pilot else model_name
    npz, js = dest / f"{stem}.npz", dest / f"{stem}.json"
    if npz.exists() or js.exists(): raise FileExistsError(f"Refusing to overwrite {dest / stem}")
    if spec is None:
        cfg, dataset, run_dir, expected_counts, expected_rmse = (load_spec("spring", model_name, budget) if scope == "spring"
                                                                  else temporal_spec(scope, model_name, budget))
    else:
        cfg, dataset, run_dir, expected_counts, expected_rmse = spec
    checkpoints = list(run_dir.rglob("checkpoint__best.pth"))
    if len(checkpoints) != 1: raise ValueError(f"Expected one best checkpoint: {run_dir}")
    enc_name, _, _, bands = SPECS[model_name]
    enc = OmegaConf.load(encoder_config_path(enc_name)); enc.input_bands = {"optical": bands}
    enc.encoder_weights = str((PANGAEA / enc.encoder_weights).resolve())
    if not Path(enc.encoder_weights).is_file(): raise FileNotFoundError(enc.encoder_weights)
    fix_seed(SEED)
    network = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(enc), finetune=True)
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
    network.load_state_dict(checkpoint["model"], strict=True); epoch = int(checkpoint["epoch"]); del checkpoint
    network = network.cuda().eval()
    if not isinstance(network.dropout, torch.nn.Dropout2d) or network.dropout.p != .1:
        raise ValueError("Unexpected regression-head dropout")
    if any(module.training for module in network.modules()): raise ValueError("Teacher is not in evaluation mode")
    num = min(len(dataset), 16) if pilot else len(dataset)
    data = loader(View(dataset, preprocessor(cfg, bands, int(enc.input_size)), list(range(num))), 4)
    counts_expected = [int(x) for x in expected_counts]
    ranks = sample_ranks(counts_expected) if not pilot else None
    totals = torch.zeros((8, 4), dtype=torch.float64, device="cuda")
    seen = np.zeros(4, dtype=np.int64); samples = [[[] for _ in range(4)] for _ in LABELS]
    with torch.inference_mode():
        for step, (image, target, _) in enumerate(data, 1):
            image = image.cuda(non_blocking=True); target = target.cuda(non_blocking=True)
            inputs = {"optical": image.unsqueeze(2)}
            features = network._forward_feature(network.neck(network.encoder(inputs)))
            deterministic = head(network, features, (256, 256))
            if step == 1 or (scope == "annual_march" and not pilot):
                expected = network(inputs, output_shape=(256, 256))[:, 0]
                torch.testing.assert_close(deterministic, expected, rtol=1e-5, atol=1e-5)
            network.dropout.train()
            if step == 1:
                state = torch.cuda.get_rng_state()
                fast = head(network, features, (256, 256)); torch.cuda.set_rng_state(state)
                full = network(inputs, output_shape=(256, 256))[:, 0]
                torch.testing.assert_close(fast, full, rtol=1e-5, atol=1e-5)
            mean, std = mc_head(network, features, (256, 256))
            network.dropout.eval()
            ref, det_error, bins, count, _ = batch_statistics(deterministic, target)
            if not torch.isfinite(mean).all() or not torch.isfinite(std).all(): raise ValueError("Non-finite MC predictions")
            error = mean.reshape(-1).double() - ref.double(); uncertainty = std.reshape(-1).double(); absolute = error.abs()
            def weighted(values): return torch.bincount(bins, weights=values, minlength=4)
            totals += torch.stack((count, weighted(det_error.square()), weighted(error.square()), weighted(absolute),
                                   weighted(uncertainty), weighted(uncertainty.square()), weighted(absolute.square()), weighted(uncertainty*absolute)))
            for i, batch_count in enumerate(count.cpu().tolist()):
                offsets = sample_offsets(ranks[i], int(seen[i]), int(batch_count)) if ranks is not None else np.empty(0, dtype=np.int64)
                if len(offsets):
                    locations = torch.nonzero(bins == i, as_tuple=False).flatten()
                    chosen = locations[torch.as_tensor(offsets, device="cuda", dtype=torch.long)]
                    for target_list, tensor in zip(samples[i], (ref, deterministic.reshape(-1), mean.reshape(-1), std.reshape(-1))):
                        target_list.append(tensor[chosen].float().cpu().numpy())
                seen[i] += batch_count
            if step % 100 == 0 or step == len(data):
                print(f"{'pilot/' if pilot else ''}{budget}/{model_name}: {min(step*4,num)}/{num} observations", flush=True)
    values = totals.cpu().numpy()
    if not pilot and ([int(x) for x in values[0]] != counts_expected or seen.tolist() != counts_expected):
        raise ValueError("Reference-pixel counts differ from earlier evaluation")
    overall = summarize(values.sum(axis=1))
    by_bin = [summarize(values[:, i]) if values[0, i] else {"pixels": 0} for i in range(4)]
    if not pilot and expected_rmse is not None and abs(overall["deterministic_rmse"] - expected_rmse) > .0011:
        raise ValueError(f"Deterministic RMSE differs: {overall['deterministic_rmse']} versus {expected_rmse}")
    output = {"teacher": model_name, "training_budget": budget, "scope": scope, "seed": SEED,
              "test_observations": num, "test_chips": len(dataset.id_list),
              "mc_passes": PASSES, "dropout": "regression head Dropout2d(p=0.1) only", "std_ddof": 1, "batch_size": 4,
              "checkpoint": str(checkpoints[0]), "checkpoint_epoch": epoch, "saved_deterministic_rmse": expected_rmse,
              "test_data": "all available annual chip-months" if scope == "annual_year" else "matched March test images",
              "normalization": "full-year training statistics" if scope.startswith("annual_") else "training-subset statistics",
              "overall": overall, "bins": [{"bin": label, **item} for label, item in zip(LABELS, by_bin)],
              "note": "Dropout spread is a head-only, uncalibrated uncertainty proxy; correlation is descriptive over spatially dependent pixels."
                      + (" Annual observations from the same chip share a reference map." if scope == "annual_year" else "")}
    dest.mkdir(parents=True, exist_ok=True)
    if not pilot:
        arrays = {}
        for i in range(4):
            for field, chunks in zip(("truth", "deterministic", "mc_mean", "mc_std"), samples[i]):
                array = np.concatenate(chunks)
                if len(array) != len(ranks[i]): raise ValueError("Incomplete sampled pixels")
                arrays[f"{field}_{i}"] = array
        with npz.open("xb") as f: np.savez_compressed(f, **arrays)
    with js.open("x") as f: json.dump(output, f, indent=2); f.write("\n")
    print(f"Saved {js}: deterministic RMSE {overall['deterministic_rmse']:.4f}, MC RMSE {overall['mc_mean_rmse']:.4f}, mean SD {overall['mean_dropout_std']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("model", choices=MODELS); p.add_argument("budget", choices=("full", "random10")); p.add_argument("--pilot", action="store_true")
    p.add_argument("--scope", choices=("spring", "one_month", "annual_march", "annual_year"), default="spring")
    args = p.parse_args(); run(args.model, args.budget, args.pilot, args.scope)


if __name__ == "__main__": main()
