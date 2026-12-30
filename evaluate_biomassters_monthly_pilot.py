"""CPU-only annual-teacher monthly pilot on paired complete-year test chips."""
import argparse
import collections
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from biomassters_kd import PANGAEA, SEED, SPECS, View, preprocessor
from evaluate_biomassters_bins import bin_sums
from evaluate_biomassters_year_seasons import config

ROOT = Path.home() / "tessera-test"
OUTPUT = ROOT / "data/biomassters_monthly_pilot_01"
N_CHIPS = 80


def select_complete_chips(chip_ids, observations, count, seed):
    months = collections.defaultdict(set)
    for i, month in observations:
        if i not in range(len(chip_ids)) or month not in range(12) or month in months[i]:
            raise ValueError("Invalid or duplicated monthly observation")
        months[i].add(month)
    eligible = sorted(chip_ids[i] for i, available in months.items() if len(available) == 12)
    if len(set(chip_ids)) != len(chip_ids) or not 1 <= count <= len(eligible):
        raise ValueError("Invalid chip IDs or sample size")
    return sorted(np.random.default_rng(seed).choice(eligible, count, replace=False).tolist()), len(eligible)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    torch.set_num_threads(6)
    cfg = config("spring"); cfg.months = list(range(12))
    dataset = instantiate(cfg, split="test")
    chip_ids = list(dataset.id_list.astype(str))
    if len(chip_ids) != 2773: raise ValueError("Unexpected official test chip count")
    chosen, eligible_count = select_complete_chips(chip_ids, dataset.observations, N_CHIPS, SEED)
    selected = set(chosen)
    indices = [j for j, (i, _) in enumerate(dataset.observations) if chip_ids[i] in selected]
    if len(indices) != 12*N_CHIPS: raise ValueError("Selected chip/month count mismatch")
    enc_name, _, _, bands = SPECS["terramind"]
    enc = OmegaConf.load(PANGAEA / "configs/encoder" / (enc_name + ".yaml")); enc.input_bands = {"optical": bands}
    model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(enc), finetune=True)
    checkpoints = ([str(args.checkpoint.resolve())] if args.checkpoint is not None else
                   glob.glob(str(ROOT / "data/runs/biomassters_year_seasons_01/teacher/terramind/**/checkpoint__best.pth"), recursive=True))
    if len(checkpoints) != 1 or not Path(checkpoints[0]).is_file(): raise ValueError("Expected one annual TerraMind checkpoint")
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
    epoch = int(checkpoint["epoch"]); model.load_state_dict(checkpoint["model"], strict=True); del checkpoint
    model = model.cpu().eval()
    view = View(dataset, preprocessor(cfg, bands), indices)
    loader = DataLoader(view, batch_size=2, num_workers=0)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"seed": SEED, "test_chips": len(chip_ids), "eligible_with_12_files": eligible_count,
                "sample_chips": N_CHIPS, "selected_chip_ids": chosen, "observations": len(indices),
                "selection": "uniform random among test chips with all 12 files, no cloud or validity filtering",
                "checkpoint": checkpoints[0], "checkpoint_epoch": epoch, "device": "CPU"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []; start = time.monotonic()
    with (output / "observations.jsonl").open("x") as out, torch.inference_mode():
        for step, (image, target, original_indices) in enumerate(loader, 1):
            pred = model({"optical": image.unsqueeze(2)}, output_shape=(256, 256))[:, 0]
            for k, index in enumerate(original_indices.tolist()):
                chip_idx, month = dataset.observations[index]
                counts, sse = bin_sums(pred[k], target[k])
                counts = counts.tolist(); sse = sse.tolist()
                if sum(counts) != 256*256: raise ValueError("Unexpected label pixel count")
                record = {"chip_id": chip_ids[chip_idx], "month": month,
                          "counts": counts[:3] + [sum(counts[3:])], "squared_errors": sse[:3] + [sum(sse[3:])]}
                records.append(record); out.write(json.dumps(record) + "\n")
            if step % 25 == 0 or step == len(loader):
                out.flush(); print(f"Monthly teacher: {len(records)}/{len(indices)} images in {time.monotonic()-start:.0f}s", flush=True)
    if len(records) != 12*N_CHIPS or any(sum(r["month"] == m for r in records) != N_CHIPS for m in range(12)):
        raise ValueError("Incomplete pilot")
    (output / "completed.json").write_text(json.dumps({"observations": len(records), "elapsed_seconds": time.monotonic()-start}, indent=2) + "\n")
    print(f"Monthly teacher pilot completed: {output}", flush=True)


if __name__ == "__main__": main()
