"""Compare all saved models on the common valid GEDI test pixels."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_biomass_bins import bin_sums
from train_hybiomass import PreparedDataset, UNet, enmap_path

BASE = Path("data/runs")
ALPHA = Path("data/alphaearth_prepared")
RUNS = {"tessera": ("tessera_v11_unet_02", 128), "enmap": ("enmap_unet_01", 202),
        "alphaearth": ("alphaearth_unet_01", 64)}


class CommonDataset(PreparedDataset):
    def __getitem__(self, index):
        inputs, _ = super().__getitem__(index)
        with np.load(self.paths[index], allow_pickle=False) as data:
            target = data["target"].astype(np.float32)
            valid = data["valid"].astype(bool)
        with np.load(enmap_path(self.paths[index], ALPHA), allow_pickle=False) as data:
            valid &= data["valid"]
        target[~valid] = np.nan
        return inputs, torch.from_numpy(target).unsqueeze(0), self.paths[index].parts[-3]


def evaluate(mode, run, channels, paths):
    manifest = json.loads((run / "manifest.json").read_text())
    extra = (Path("data/enmap"), np.array(manifest["input_mean"], np.float32),
             np.array(manifest["input_std"], np.float32)) if mode == "enmap" else (None, None, None)
    ds = CommonDataset(paths, manifest["target_mean"], manifest["target_std"], *extra,
                       input_channels=channels, embedding_dir=ALPHA if mode == "alphaearth" else None)
    loader = DataLoader(ds, batch_size=4, num_workers=6, pin_memory=True)
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model = UNet(channels).cuda().eval(); model.load_state_dict(ckpt["model"])
    regions = defaultdict(lambda: {"n": 0, "sse": 0., "sum": 0., "sum2": 0., "patches": 0, "patch_rmse": 0.,
                                   "bins_n": [0]*5, "bins_sse": [0.]*5})
    with torch.inference_mode():
        for i, (x, y, names) in enumerate(loader, 1):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x).float()
            pred = (pred.double() * manifest["target_std"] + manifest["target_mean"]).clamp_min(0)
            for p, t, name in zip(pred, y, names):
                mask = torch.isfinite(t); actual = t[mask].double(); diff = p[mask] - actual
                if not len(actual):
                    continue
                a = regions[name]; a["n"] += len(actual); a["sse"] += diff.square().sum().item()
                a["sum"] += actual.sum().item(); a["sum2"] += actual.square().sum().item()
                a["patches"] += 1; a["patch_rmse"] += diff.square().mean().sqrt().item()
                bn, bs = bin_sums(p, t)
                a["bins_n"] = (np.asarray(a["bins_n"]) + bn.cpu().numpy()).tolist()
                a["bins_sse"] = (np.asarray(a["bins_sse"]) + bs.cpu().numpy()).tolist()
            if i % 100 == 0 or i == len(loader):
                print(f"{mode}: {i}/{len(loader)} batches", flush=True)
    return {"epoch": ckpt["epoch"], "regions": dict(regions)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geographic", action="store_true", help="Evaluate North America holdout runs")
    args = parser.parse_args()
    runs = ({"tessera": ("tessera_north_america_holdout_01", 128),
             "enmap": ("enmap_north_america_holdout_01", 202),
             "alphaearth": ("alphaearth_north_america_holdout_01", 64)} if args.geographic else RUNS)
    output = BASE / ("north_america_holdout_common_mask.json" if args.geographic else "common_mask_comparison.json")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    manifests = [json.loads((BASE / name / "manifest.json").read_text()) for name, _ in runs.values()]
    reference = manifests[0]["splits"]["test"]
    if manifests[1]["splits"]["test"] != reference:
        raise ValueError("EnMAP test patch split differs from TESSERA")
    alpha_paths = set(manifests[2]["splits"]["test"])
    if not alpha_paths.issubset(reference):
        raise ValueError("AlphaEarth test patches differ from TESSERA")
    paths = [Path(path) for path in reference if path in alpha_paths]
    if not paths:
        raise ValueError("No common test patches")
    print(f"Evaluating {len(paths)}/{len(reference)} common test patches", flush=True)
    results = {mode: evaluate(mode, BASE / run, channels, paths) for mode, (run, channels) in runs.items()}
    for region in results["tessera"]["regions"]:
        a = results["tessera"]["regions"][region]
        for mode in ("enmap", "alphaearth"):
            b = results[mode]["regions"][region]
            if (a["n"], a["bins_n"]) != (b["n"], b["bins_n"]):
                raise ValueError(f"Common label counts differ in {region}")
    with output.open("x") as f:
        json.dump(results, f, indent=2); f.write("\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
