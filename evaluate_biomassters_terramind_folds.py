"""Evaluate each new TerraMind 10% fold and summarize with the existing first fold."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import DATA as MARCH, PANGAEA, SEED, SPECS, fix_seed
from evaluate_biomassters_subset_bins import evaluate, read_test_rmse
from evaluate_biomassters_three_month_bins import configuration
from prepare_biomassters_terramind_folds import FOLDS, MANIFESTS, OUTPUT as VIEWS, read_ids

ROOT = Path.home() / "tessera-test"
RUN = ROOT / "data/runs/biomassters_terramind_folds_01"
OUTPUT = RUN / "evaluation"
OTHER_RUN = ROOT / "data/runs/biomassters_other_teachers_folds_01"
REFERENCE = ROOT / "results/biomassters_bin_rmse_01/results.json"
BASELINES = {"one_month": ROOT / "results/biomassters_subset_bin_rmse_01/results.json",
             "three_month": ROOT / "results/biomassters_3month_bins_01/results.json"}
MODES = ("one_month", "three_month")


def summarize(items):
    if len(items) != 10: raise ValueError("Expected ten folds")
    scores = [item["raw_five_bin_statistics"]["overall_rmse"] for item in items]
    bins = list(zip(*(item["bin_rmse"] for item in items)))
    if any(len(x) != 4 for x in (item["bin_rmse"] for item in items)):
        raise ValueError("Expected four biomass bins")
    return {"n": len(items), "overall_mean": statistics.mean(scores), "overall_sample_sd": statistics.stdev(scores),
            "bin_mean": [statistics.mean(v) for v in bins], "bin_sample_sd": [statistics.stdev(v) for v in bins]}


def evaluate_fold(mode, fold, model_name="terramind"):
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise RuntimeError("CUDA unavailable or less than 10 GiB free")
    run_root = RUN if model_name == "terramind" else OTHER_RUN
    out_root = OUTPUT if model_name == "terramind" else OTHER_RUN / "evaluation" / model_name
    output = out_root / mode / f"{fold}.json"
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    view = VIEWS / mode / fold; ready = json.loads((view / "ready.json").read_text())
    manifest_bytes = (MANIFESTS / f"{fold}.json").read_bytes(); chips = json.loads(manifest_bytes)["chip_ids"]
    expected_months = [6] if mode == "one_month" else [6, 7, 8]
    if (ready["splits"] != {"train": len(chips), "val": 1640, "test": 2773}
            or ready["training_months"] != expected_months or ready["evaluation_month"] != 6
            or ready["training_observations"] != len(chips) * len(expected_months)
            or ready["source_manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest()
            or read_ids(view / "train_Data_list.csv") != chips):
        raise ValueError("Prepared view does not match the saved fold")
    for split in ("val", "test"):
        if (view / f"{split}_Data_list.csv").read_bytes() != (MARCH / f"{split}_Data_list.csv").read_bytes():
            raise ValueError(f"{split} split differs")
    cfg = configuration(view, ready["statistics"]); test = instantiate(cfg, split="test")
    if len(test) != 2773: raise ValueError("Unexpected test set size")
    run = run_root / "teachers" / mode / fold / model_name
    checkpoints = list(run.rglob("checkpoint__best.pth"))
    if len(checkpoints) != 1: raise ValueError(f"Expected one best checkpoint: {run}")
    enc_name, _, _, bands = SPECS[model_name]
    enc = OmegaConf.load(PANGAEA / "configs/encoder" / (enc_name + ".yaml")); enc.input_bands = {"optical": bands}
    model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(enc), finetune=True)
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(checkpoint["model"], strict=True); epoch = int(checkpoint["epoch"]); del checkpoint
    fix_seed(SEED)
    counts = json.loads(REFERENCE.read_text())["bin_counts"]
    result = evaluate(model, test, cfg, bands, read_test_rmse((run / "launcher.log").read_text(errors="replace")), True, counts, f"{mode}_{fold}")
    result.update({"checkpoint": str(checkpoints[0]), "checkpoint_epoch": epoch, "training_chips": len(chips),
                   "training_observations": ready["training_observations"], "training_months": expected_months,
                   "normalization": "subset training imagery", "seed": SEED, "source_manifest_sha256": ready["source_manifest_sha256"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f: json.dump(result, f, indent=2); f.write("\n")
    print(f"Saved {output}", flush=True)


def summarize_all(model_name="terramind"):
    out_root = OUTPUT if model_name == "terramind" else OTHER_RUN / "evaluation" / model_name
    output = out_root / "results.json"
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    results = {}; summaries = {}
    for mode in MODES:
        first = json.loads(BASELINES[mode].read_text())[f"{model_name}_random10"]
        items = [first] + [json.loads((out_root / mode / f"{fold}.json").read_text()) for fold in FOLDS[1:]]
        expected_counts = first["counts"]
        if any(item["counts"] != expected_counts for item in items): raise ValueError(f"Different test pixels: {mode}")
        results[mode] = {fold: item for fold, item in zip(FOLDS, items)}
        summaries[mode] = summarize(items)
    with output.open("x") as f:
        json.dump({"results": results, "summary": summaries, "seed": SEED,
                   "note": "Ten disjoint chip folds; first fold reused from existing teacher evaluation; subset-specific normalization."}, f, indent=2); f.write("\n")
    print(json.dumps(summaries, indent=2), flush=True)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="action", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("mode", choices=MODES); e.add_argument("fold", choices=FOLDS[1:])
    e.add_argument("--model", choices=("terramind", "ssl4eo", "dofa"), default="terramind")
    s = sub.add_parser("summarize"); s.add_argument("--model", choices=("terramind", "ssl4eo", "dofa"), default="terramind")
    args = parser.parse_args()
    if args.action == "evaluate": evaluate_fold(args.mode, args.fold, args.model)
    else: summarize_all(args.model)


if __name__ == "__main__": main()
