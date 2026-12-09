"""Evaluate the median-90 SSL4EO teacher on the same reference-pixel bins."""
import json
import re
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import DATA, PANGAEA, SEED, SPECS, View, fix_seed, loader, preprocessor
from evaluate_biomassters_bins import bin_sums, result_for
from summarize_biomassters_bins import four_bins

ROOT = Path.home() / "tessera-test"
SUBSET = ROOT / "data/biomassters_median90_train_01"
RUN = ROOT / "data/runs/biomassters_median90_teachers_01/ssl4eo"
OUTPUT = ROOT / "data/runs/biomassters_median90_ssl4eo_bin_rmse_01"
BASELINE = ROOT / "results/biomassters_bin_rmse_01/four_bins.json"
REFERENCE = ROOT / "results/biomassters_bin_rmse_01/results.json"


def compare_bins(reference, candidate):
    if len(reference) != 4 or len(candidate) != 4:
        raise ValueError("Expected four biomass bins")
    return [b-a for a, b in zip(reference, candidate)]


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    free, _ = torch.cuda.mem_get_info()
    if free < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free; stopping to protect active training")
    if (SUBSET / "test_Data_list.csv").read_bytes() != (DATA / "test_Data_list.csv").read_bytes():
        raise ValueError("Test split differs from the original experiment")
    ready = json.loads((SUBSET / "ready.json").read_text())
    if ready["splits"] != {"train": 668, "val": 1640, "test": 2773}:
        raise ValueError("Unexpected split sizes")
    cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
    cfg.root_path = str(SUBSET); cfg.multi_temporal = 1; cfg.temp = 6
    cfg.data_mean.optical = ready["statistics"]["mean"]; cfg.data_std.optical = ready["statistics"]["std"]
    fix_seed(SEED); test = instantiate(cfg, split="test")
    if len(test) != 2773: raise ValueError("Unexpected test set size")
    enc_name, _, _, bands = SPECS["ssl4eo"]
    e = OmegaConf.load(PANGAEA / "configs/encoder" / (enc_name + ".yaml")); e.input_bands = {"optical": bands}
    model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(e), finetune=True)
    checkpoints = list(RUN.rglob("checkpoint__best.pth"))
    if len(checkpoints) != 1: raise ValueError("Expected one completed SSL4EO best checkpoint")
    ckpt = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(ckpt["model"], strict=True); epoch = int(ckpt["epoch"]); del ckpt
    model = model.cuda().eval(); counts = torch.zeros(5, device="cuda", dtype=torch.int64)
    errors = torch.zeros(5, device="cuda", dtype=torch.float64)
    data = loader(View(test, preprocessor(cfg, bands), list(range(len(test)))), 4)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for i, (image, target, _) in enumerate(data, 1):
            target = target.cuda(non_blocking=True)
            pred = model({"optical": image.cuda(non_blocking=True).unsqueeze(2)}, output_shape=(256, 256))[:, 0]
            n, sse = bin_sums(pred, target); counts += n; errors += sse
            if i % 100 == 0 or i == len(data): print(f"SSL4EO: {min(i*4, len(test))}/{len(test)} test chips", flush=True)
    previous = json.loads(REFERENCE.read_text())
    if counts.cpu().tolist() != previous["bin_counts"]:
        raise ValueError("Reference-pixel counts differ from the earlier bin evaluation")
    log = (RUN / "launcher.log").read_text(errors="replace")
    matches = re.findall(r"\[test\] ------- MSE and RMSE --------.*?\bRMSE\s+([0-9.]+)", log, re.DOTALL)
    if not matches: raise ValueError("Missing completed SSL4EO test metric")
    current = result_for(counts, errors, float(matches[-1]))
    four_counts, four_rmse = four_bins(current["counts"], current["squared_error_sums"])
    baseline = json.loads(BASELINE.read_text())
    if four_counts != baseline["counts"]: raise ValueError("Four-bin counts differ")
    old = baseline["teachers_regularized"]["ssl4eo"]
    result = {"selection": "training chip reference median >90 Mg/ha", "training_chips": 668,
              "checkpoint": str(checkpoints[0]), "checkpoint_epoch": epoch, "test_chips": len(test),
              "bins": baseline["bins"], "pixel_counts": four_counts, "full_data_rmse": old,
              "median90_rmse": four_rmse, "difference_median90_minus_full": compare_bins(old, four_rmse),
              "median90_overall_rmse": current["overall_rmse"], "raw_five_bin_statistics": current,
              "normalization": "recomputed from the 668 selected training chips"}
    with (OUTPUT / "results.json").open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
