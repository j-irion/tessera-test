"""Extract TerraMind features for one HyBiomass patch using public Sentinel-2 L2A."""
import argparse
import csv
import json
import os
import tempfile
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import rasterio
import requests
import torch
from affine import Affine
from hydra.utils import instantiate
from omegaconf import OmegaConf
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject, transform_bounds
from scipy.ndimage import binary_erosion
from shapely.geometry import box, shape

ASSETS = ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "nir09", "swir16", "swir22"]
MEAN = np.array([1390.458, 1503.317, 1718.197, 1853.910, 2199.100, 2779.975, 2987.011, 3083.234, 3132.220, 3162.988, 2424.884, 1857.648], np.float32)
STD = np.array([2106.761, 2141.107, 2038.973, 2134.138, 2085.321, 1889.926, 1820.257, 1871.918, 1753.829, 1797.379, 1434.261, 1334.311], np.float32)
STAC = "https://earth-search.aws.element84.com/v1/search"


def read_window(asset, crs, transform, resampling):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3", AWS_NO_SIGN_REQUEST="YES"), rasterio.open(asset["href"]) as source:
        with WarpedVRT(source, crs=crs, transform=transform, width=224, height=224, resampling=resampling) as vrt:
            return vrt.read(1, masked=True)


def find_scenes(bounds, acquired):
    start = (acquired - timedelta(days=30)).strftime("%Y-%m-%dT00:00:00Z")
    end = (acquired + timedelta(days=30)).strftime("%Y-%m-%dT23:59:59Z")
    response = requests.get(STAC, params={"collections": "sentinel-2-l2a", "bbox": ",".join(map(str, bounds)),
                                        "datetime": f"{start}/{end}", "limit": 1000}, timeout=60)
    response.raise_for_status()
    result = response.json()
    scenes = []
    for _ in range(20):
        page = result["features"]
        scenes.extend(page)
        next_url = next((link["href"] for link in result.get("links", []) if link.get("rel") == "next"), None)
        if not page or not next_url:
            break
        if not next_url.startswith(STAC + "?"):
            raise ValueError("Unexpected STAC pagination URL")
        response = requests.get(next_url, timeout=60)
        response.raise_for_status()
        result = response.json()
    else:
        raise ValueError("Too many Sentinel-2 scene pages; narrow the date range")
    candidates = [s for s in scenes if shape(s["geometry"]).covers(box(*bounds))]
    candidates.sort(key=lambda s: abs((datetime.fromisoformat(s["properties"]["datetime"].replace("Z", "+00:00")) - acquired).total_seconds()))
    return candidates


def median_composite(images, masks):
    if not images:
        raise ValueError("No cloud-free Sentinel-2 observations")
    stack = np.stack(images).astype(np.float32)
    mask = np.stack(masks)
    stack = np.where(mask[:, None], stack, np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        median = np.nanmedian(stack, axis=0)
    return median, mask.any(axis=0), mask.sum(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path.home() / "tessera-test/data/prepared/europe/07626/024.npz")
    parser.add_argument("--output", type=Path, default=Path.home() / "tessera-test/data/terramind_composite_pilot/europe/07626/024.npz")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    with np.load(args.reference, allow_pickle=False) as patch:
        transform = Affine(*patch["transform"]); crs = str(patch["crs"]); target = patch["target"].copy(); ref_valid = patch["valid"].copy()
    csv_path = Path.home() / "tessera-test/data/hybiomass_tiles_datetime_ids.csv"
    with csv_path.open() as f:
        dates = [row["datetime_id"] for row in csv.DictReader(f) if row["tile_index"] == args.reference.parent.name]
    if len(dates) != 1:
        raise ValueError("Expected exactly one EnMAP acquisition date")
    acquired = datetime.strptime(dates[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    t224 = transform * Affine.scale(128 / 224, 128 / 224)
    bounds = transform_bounds(crs, "EPSG:4326", transform.c, transform.f + 128*transform.e,
                              transform.c + 128*transform.a, transform.f, densify_pts=21)
    candidates = find_scenes(bounds, acquired)
    images, masks, sources = [], [], []
    for scene in candidates:
        print(f"Checking cloud mask: {scene['id']}", flush=True)
        scl = read_window(scene["assets"]["scl"], crs, t224, Resampling.nearest)
        clear = (~np.ma.getmaskarray(scl)) & np.isin(scl.data, [4, 5, 6])
        clear = binary_erosion(clear, structure=np.ones((3, 3), dtype=bool), border_value=1)
        if not clear.any():
            continue
        bands = []
        for i, key in enumerate(ASSETS, 1):
            asset = scene["assets"][key]
            raster = read_window(asset, crs, t224, Resampling.bilinear)
            clear &= ~np.ma.getmaskarray(raster)
            meta = asset["raster:bands"][0]
            bands.append((raster.filled(0).astype(np.float32) * meta["scale"] + meta.get("offset", 0)) * 10000)
            print(f"{scene['id']}: read Sentinel-2 bands {i}/{len(ASSETS)} ({key})", flush=True)
        if clear.any():
            images.append(np.stack(bands)); masks.append(clear)
            sources.append({"id": scene["id"], "datetime": scene["properties"]["datetime"],
                            "clear_fraction": float(clear.mean())})
    composite, clear, count = median_composite(images, masks)
    print(f"Composite: {len(images)} scenes, clear coverage {clear.mean():.2%}", flush=True)
    x = (composite - MEAN[:, None, None]) / STD[:, None, None]
    x[:, ~clear] = 0
    model_config = OmegaConf.load(Path.home() / "pangaea-bench/configs/encoder/terramind_large.yaml")
    model = instantiate(model_config).cuda().eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        features = model({"optical": torch.from_numpy(x)[None, :, None].cuda()})[-1].float().cpu().numpy()[0]
    if features.shape != (1024, 14, 14) or not np.isfinite(features).all():
        raise ValueError("Unexpected TerraMind spatial features")
    fraction = np.zeros((128, 128), dtype=np.float32)
    reproject(clear.astype(np.float32), fraction, src_transform=t224, src_crs=crs, dst_transform=transform,
              dst_crs=crs, resampling=Resampling.average)
    valid = (fraction >= 0.9999) & ref_valid
    target[~valid] = np.nan
    if not np.isfinite(target).any():
        raise ValueError("No common GEDI labels after cloud masking")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".terramind-", suffix=".npz", dir=args.output.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, features=features, target=target, valid=valid, scene_count=count,
                                sources=json.dumps(sources), enmap_datetime=dates[0], crs=crs,
                                transform=tuple(transform)[:6])
        os.link(temporary, args.output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(f"Saved {args.output}: {features.shape}, {np.isfinite(target).sum()} labels, clear {clear.mean():.2%}", flush=True)


if __name__ == "__main__":
    main()
