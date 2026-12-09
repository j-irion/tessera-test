"""Evaluate the original full-data BioMassters teachers using existing test bins."""
import json
import re
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import PANGAEA, SEED, SPECS, View, configurations, fix_seed, loader, preprocessor
from evaluate_biomassters_bins import bin_sums, result_for
from summarize_biomassters_bins import four_bins

ROOT = Path.home() / "tessera-test/data/runs"
SOURCE = ROOT / "biomassters_singlemonth_continue_01"
OUTPUT = ROOT / "biomassters_bin_rmse_01/original_teachers.json"


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    reference = json.loads((OUTPUT.parent / "results.json").read_text())
    cfg = configurations(); test = instantiate(cfg, split="test")
    if len(test) != reference["test_chips"]: raise ValueError("Unexpected test split size")
    fix_seed(SEED); device = torch.device("cuda"); results = {}
    for name in ("ssl4eo", "dofa", "terramind"):
        enc_name, _, _, bands = SPECS[name]
        e = OmegaConf.load(PANGAEA / "configs/encoder" / (enc_name + ".yaml")); e.input_bands = {"optical": bands}
        enc = instantiate(e)
        model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=enc, finetune=True)
        paths = list((SOURCE / name).rglob("checkpoint__best.pth"))
        if len(paths) != 1: raise ValueError(f"Expected one best checkpoint: {name}")
        ckpt = torch.load(paths[0], map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(ckpt["model"], strict=True); epoch = int(ckpt["epoch"]); del ckpt
        model = model.cuda().eval(); counts = torch.zeros(5, device=device, dtype=torch.int64)
        errors = torch.zeros(5, device=device, dtype=torch.float64)
        data = loader(View(test, preprocessor(cfg, bands), list(range(len(test)))), 4)
        with torch.inference_mode():
            for i, (image, target, _) in enumerate(data, 1):
                target = target.cuda(non_blocking=True)
                pred = model({"optical": image.cuda(non_blocking=True).unsqueeze(2)}, output_shape=(256, 256))[:, 0]
                n, e = bin_sums(pred, target); counts += n; errors += e
                if i % 100 == 0 or i == len(data): print(f"{name} original: {min(i*4, len(test))}/{len(test)} chips", flush=True)
        if counts.cpu().tolist() != reference["bin_counts"]: raise ValueError("Test pixel counts do not match")
        log = (SOURCE / name / "launcher.log").read_text(errors="replace")
        matches = re.findall(r"\[test\] ------- MSE and RMSE --------.*?\bRMSE\s+([0-9.]+)", log, re.DOTALL)
        if not matches: raise ValueError("Missing original test metric")
        result = result_for(counts, errors, float(matches[-1]))
        result["checkpoint_epoch"] = epoch
        result["four_bin_rmse"] = four_bins(result["counts"], result["squared_error_sums"])[1]
        results[name] = result
        del model, enc
        torch.cuda.empty_cache()
    with OUTPUT.open("x") as f:
        json.dump(results, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
