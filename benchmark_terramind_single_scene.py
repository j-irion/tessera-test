"""Benchmark deterministic, single-scene Sentinel-2 TerraMind preparation."""
import csv
import json
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import torch
from affine import Affine
from hydra.utils import instantiate
from omegaconf import OmegaConf
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from scipy.ndimage import binary_erosion

from terramind_imagery_pilot import ASSETS, MEAN, STD, find_scenes, read_window
from train_hybiomass import split_for_tile

ROOT = Path.home() / "tessera-test"
OUTPUT = ROOT / "data/terramind_single_scene_benchmark_01"
REGIONS = ("africa", "australasia", "europe", "north_america", "north_asia", "south_america", "south_asia")
COUNTS = {"train": 3, "val": 2, "test": 2}


def sample_paths(paths, seed=42):
    groups = {(region, split): {} for region in REGIONS for split in COUNTS}
    for path in sorted(paths):
        region, tile = path.parts[-3:-1]
        if region in REGIONS:
            groups[region, split_for_tile(tile, seed)].setdefault(tile, []).append(path)
    rng = random.Random(seed)
    selected = []
    for region in REGIONS:
        for split, count in COUNTS.items():
            tiles = sorted(groups[region, split])
            if len(tiles) < count:
                raise ValueError(f"Not enough distinct {region} {split} tiles")
            for tile in rng.sample(tiles, count):
                selected.append((region, split, rng.choice(groups[region, split][tile])))
    return selected


def prepare(path, acquired, model, output_root=OUTPUT, verbose=True):
    started = time.monotonic()
    with np.load(path, allow_pickle=False) as patch:
        transform = Affine(*patch["transform"]); crs = str(patch["crs"])
        target = patch["target"].copy(); ref_valid = patch["valid"].copy()
    reference_labels = int(np.isfinite(target).sum())
    t224 = transform * Affine.scale(128 / 224, 128 / 224)
    bounds = transform_bounds(crs, "EPSG:4326", transform.c, transform.f + 128*transform.e,
                              transform.c + 128*transform.a, transform.f, densify_pts=21)
    candidates = find_scenes(bounds, acquired)
    search_seconds = time.monotonic() - started
    checked = 0
    for scene in candidates[:3]:
        checked += 1
        if verbose:
            print(f"Checking {scene['id']} ({checked}/3)", flush=True)
        scl = read_window(scene["assets"]["scl"], crs, t224, Resampling.nearest)
        clear = (~np.ma.getmaskarray(scl)) & np.isin(scl.data, [4, 5, 6])
        clear = binary_erosion(clear, structure=np.ones((3, 3), dtype=bool), border_value=1)
        if clear.mean() < 0.95:
            if verbose:
                print(f"Cloud mask clear {clear.mean():.1%}; rejecting scene", flush=True)
            continue
        bands = []
        for i, key in enumerate(ASSETS, 1):
            asset = scene["assets"][key]
            raster = read_window(asset, crs, t224, Resampling.bilinear)
            clear &= ~np.ma.getmaskarray(raster)
            meta = asset["raster:bands"][0]
            bands.append((raster.filled(0).astype(np.float32) * meta["scale"] + meta.get("offset", 0)) * 10000)
            if verbose:
                print(f"Read Sentinel-2 band {i}/{len(ASSETS)} ({key})", flush=True)
        if clear.mean() < 0.95:
            continue
        fraction = np.zeros((128, 128), dtype=np.float32)
        reproject(clear.astype(np.float32), fraction, src_transform=t224, src_crs=crs,
                  dst_transform=transform, dst_crs=crs, resampling=Resampling.average)
        valid = (fraction >= 0.9999) & ref_valid
        target[~valid] = np.nan
        if not np.isfinite(target).any():
            return {"status": "no_common_labels", "seconds": time.monotonic() - started}
        x = (np.stack(bands) - MEAN[:, None, None]) / STD[:, None, None]
        x[:, ~clear] = 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = model({"optical": torch.from_numpy(x)[None, :, None].cuda()})[-1].float().cpu().numpy()[0]
        if features.shape != (1024, 14, 14) or not np.isfinite(features).all():
            raise ValueError("Unexpected TerraMind spatial features")
        output = output_root / "patches" / path.parts[-3] / path.parent.name / path.name
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".terramind-", suffix=".npz", dir=output.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez_compressed(f, features=features, target=target, valid=valid, scene=scene["id"],
                                    scene_datetime=scene["properties"]["datetime"], enmap_datetime=acquired.isoformat(),
                                    crs=crs, transform=tuple(transform)[:6])
            os.link(temporary, output)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return {"status": "prepared", "seconds": time.monotonic() - started, "search_seconds": search_seconds,
                "candidates_checked": checked, "clear_fraction": float(clear.mean()),
                "common_labels": int(np.isfinite(target).sum()), "reference_labels": reference_labels,
                "scene": scene["id"],
                "scene_datetime": scene["properties"]["datetime"], "output": str(output)}
    return {"status": "no_clear_scene", "seconds": time.monotonic() - started,
            "search_seconds": search_seconds, "candidates_checked": checked, "reference_labels": reference_labels}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    selected = sample_paths((ROOT / "data/prepared").glob("*/*/*.npz"))
    with (ROOT / "data/hybiomass_tiles_datetime_ids.csv").open() as f:
        dates = {row["tile_index"]: row["datetime_id"] for row in csv.DictReader(f)}
    OUTPUT.mkdir(parents=True, exist_ok=False)
    manifest = [{"region": region, "split": split, "path": str(path)} for region, split, path in selected]
    (OUTPUT / "sample.json").write_text(json.dumps(manifest, indent=2) + "\n")
    cfg = OmegaConf.load(Path.home() / "pangaea-bench/configs/encoder/terramind_large.yaml")
    t0 = time.monotonic(); model = instantiate(cfg).cuda().eval()
    print(f"Pretrained model loaded in {time.monotonic() - t0:.1f}s; {len(selected)} patches", flush=True)
    for index, (region, split, path) in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {region}/{split}: {path}", flush=True)
        started = time.monotonic()
        try:
            acquired = datetime.strptime(dates[path.parent.name], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            result = prepare(path, acquired, model)
        except Exception as exc:
            result = {"status": "error", "seconds": time.monotonic() - started,
                      "error": f"{type(exc).__name__}: {exc}"}
        result.update(region=region, split=split, path=str(path))
        with (OUTPUT / "results.jsonl").open("a") as f:
            f.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
    print(f"Benchmark finished; results in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
