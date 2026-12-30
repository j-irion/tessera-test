"""Analyze spatial grouping of reference biomass values (connected patches, Moran I, local variance)."""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio
from scipy import ndimage

PIXEL_HA = 0.01  # 10 m x 10 m pixel = 0.01 ha
PIXELS_PER_CHIP = 256 * 256
CONNECTIVITY_8 = np.ones((3, 3), dtype=np.int32)

# Half-open ranges [lo, hi). Special masks are diagnostics and must not be summed together.
BINS = [
    ("b0_50", "0–<50", "range", 0.0, 50.0, True),
    ("b50_100", "50–<100", "range", 50.0, 100.0, True),
    ("b100_150", "100–<150", "range", 100.0, 150.0, True),
    ("b150_200", "150–<200", "range", 150.0, 200.0, True),
    ("b200_250", "200–<250", "range", 200.0, 250.0, True),
    ("b250_300", "250–<300", "range", 250.0, 300.0, True),
    ("b300plus", "300+", "range", 300.0, math.inf, True),
    ("exact0", "exact 0", "exact0", 0.0, 0.0, False),
    ("pos0_50", "0<x<50 (positive)", "pos0_50", 0.0, 50.0, False),
    ("b0_100", "0–<100 (original)", "range", 0.0, 100.0, False),
]
SIZE_BOUNDS = [(1, 10), (10, 50), (50, 100), (100, 500), (500, math.inf)]
SIZE_LABELS = [
    "1–9 px (<0.1 ha)", "10–49 px (0.1–0.5 ha)", "50–99 px (0.5–1 ha)",
    "100–499 px (1–5 ha)", "≥500 px (≥5 ha)",
]


def bin_mask(values, spec):
    _, _, kind, lo, hi, _ = spec
    if kind == "range":
        return (values >= lo) & (values < hi)
    if kind == "exact0":
        return values == 0
    if kind == "pos0_50":
        return (values > 0) & (values < 50)
    raise ValueError(f"Unknown bin kind: {kind}")


def connected_summary(mask):
    labels, count = ndimage.label(mask, structure=CONNECTIVITY_8)
    sizes = np.bincount(labels.ravel())[1:] if count else np.empty(0, dtype=np.int64)
    result = {"pixels": int(mask.sum()), "components": int(count),
              "largest_pixels": int(sizes.max()) if count else 0,
              "pixels_ge100": 0, "pixels_ge1000": 0}
    for i, (lo, hi) in enumerate(SIZE_BOUNDS):
        selected = (sizes >= lo) & (sizes < hi)
        result[f"components_c{i}"] = int(selected.sum())
        result[f"pixels_c{i}"] = int(sizes[selected].sum())
    result["pixels_ge100"] = int(result["pixels_c3"] + result["pixels_c4"])
    result["pixels_ge1000"] = int(sizes[sizes >= 1000].sum())
    return result


def neighbor_sum_count(values, connectivity=4):
    if connectivity not in (4, 8):
        raise ValueError("Neighborhood connectivity must be 4 or 8")
    arr = np.asarray(values, dtype=np.float64)
    padded = np.pad(arr, 1, mode="constant")
    weights = np.pad(np.ones_like(arr), 1, mode="constant")
    total = np.zeros_like(arr); count = np.zeros_like(arr)
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        directions += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for dy, dx in directions:
        total += padded[1 + dy:1 + dy + arr.shape[0], 1 + dx:1 + dx + arr.shape[1]]
        count += weights[1 + dy:1 + dy + arr.shape[0], 1 + dx:1 + dx + arr.shape[1]]
    return total, count


def morans_i(values):
    arr = np.asarray(values, dtype=np.float64)
    z = arr - arr.mean()
    den = float((z * z).sum())
    total, count = neighbor_sum_count(z)
    w = float(count.sum())
    if den <= 0 or w <= 0:
        return 0.0
    return float((arr.size / w) * (z * total).sum() / den)


def local_sd_map(values, size):
    arr = np.asarray(values, dtype=np.float64)
    area = float(size * size)
    count = ndimage.uniform_filter(np.ones_like(arr), size=size, mode="constant", cval=0.0) * area
    sum_x = ndimage.uniform_filter(arr, size=size, mode="constant", cval=0.0) * area
    sum_x2 = ndimage.uniform_filter(arr * arr, size=size, mode="constant", cval=0.0) * area
    mean = sum_x / count
    var = np.maximum(0.0, sum_x2 / count - mean * mean)
    return np.sqrt(var)


def analyze_array(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite non-negative 2D biomass map")
    n = values.size
    arr64 = values.astype(np.float64)
    mean = float(arr64.mean()); std = float(arr64.std())
    z = (arr64 - mean) / std if std > 1e-12 else np.zeros_like(arr64)
    neighbor_z_sum, neighbor_n = neighbor_sum_count(z, connectivity=4)
    lag_z = neighbor_z_sum / neighbor_n
    ll = (z < 0) & (lag_z < 0)
    same_sign = ((z < 0) & (lag_z < 0)) | ((z > 0) & (lag_z > 0))
    opposite = ((z < 0) & (lag_z > 0)) | ((z > 0) & (lag_z < 0))
    sds = {k: local_sd_map(values, k) for k in (3, 5, 9, 15)}
    chip = {"mean_biomass": mean, "std_biomass": std, "zero_fraction": float((values == 0).mean()),
            "fraction_0_100": float(((values >= 0) & (values < 100)).mean()),
            "moran_raw": morans_i(values), "moran_log1p": morans_i(np.log1p(values)),
            "local_sd3_mean": float(sds[3].mean()), "local_sd9_mean": float(sds[9].mean())}
    rows = []
    for spec in BINS:
        bid, label, _, _, _, primary = spec
        mask = bin_mask(values, spec)
        row = {"bin_id": bid, "bin_label": label, "primary": primary, **connected_summary(mask)}
        row.update({f"local_sd{k}_sum": float(sd[mask].sum(dtype=np.float64)) for k, sd in sds.items()})
        row.update({
            "local_sd3_lt20_pixels": int((sds[3][mask] < 20).sum()),
            "local_sd9_lt20_pixels": int((sds[9][mask] < 20).sum()),
            "lisa_low_low_pixels": int(ll[mask].sum()),
            "lisa_same_sign_pixels": int(same_sign[mask].sum()),
            "lisa_opposite_sign_pixels": int(opposite[mask].sum()),
        })
        rows.append(row)
    return chip, rows


def read_ids(path):
    with path.open(newline="") as handle:
        return [row["chip_id"] for row in csv.DictReader(handle)]


def process_chip(task):
    chip_id, split, folder = task
    with rasterio.open(Path(folder) / f"{chip_id}_agbm.tif") as src:
        values = src.read(1)
    if values.shape != (256, 256):
        raise ValueError(f"Unexpected reference map shape for {chip_id}: {values.shape}")
    chip, rows = analyze_array(values)
    chip.update({"chip_id": chip_id, "split": split})
    for row in rows:
        row.update({"chip_id": chip_id, "split": split})
    return chip, rows


def process_null_chip(task):
    chip_id, folder, index, permutations = task
    with rasterio.open(Path(folder) / f"{chip_id}_agbm.tif") as src:
        values = src.read(1)
    layouts = [("observed", 0, values)]
    flat = values.ravel()
    for rep in range(permutations):
        rng = np.random.default_rng(np.random.SeedSequence([234, index, rep]))
        layouts.append(("shuffled", rep, flat[rng.permutation(flat.size)].reshape(values.shape)))
    out = []
    for layout, rep, arr in layouts:
        chip, rows = analyze_array(arr)
        for row in rows:
            out.append({"chip_id": chip_id, "layout": layout, "rep": rep, **row,
                        "moran_raw": chip["moran_raw"], "moran_log1p": chip["moran_log1p"],
                        "local_sd3_overall": chip["local_sd3_mean"]})
    return out


def population_summary(chip_rows, bin_rows, splits):
    import pandas as pd
    chips_df = pd.DataFrame(chip_rows); bins_df = pd.DataFrame(bin_rows)
    summary = []
    for split in splits:
        cs = chips_df[chips_df["split"] == split]
        bs = bins_df[bins_df["split"] == split]
        total_chip_pixels = len(cs) * PIXELS_PER_CHIP
        for spec in BINS:
            bid, label, _, _, _, primary = spec
            g = bs[bs["bin_id"] == bid]
            present = g[g["pixels"] > 0]
            pixels = int(g["pixels"].sum())
            row = {
                "split": split, "bin_id": bid, "bin_label": label, "primary": primary,
                "pixels": pixels, "pixel_share_percent": 100.0 * pixels / total_chip_pixels,
                "chips_present": len(present), "chips_present_percent": 100.0 * len(present) / len(cs),
                "components_total": int(g["components"].sum()),
                "median_components_per_chip_present": float(present["components"].median()) if len(present) else 0.0,
                "q25_q75_components_per_chip_present": [
                    float(present["components"].quantile(0.25)), float(present["components"].quantile(0.75))
                ] if len(present) else [0.0, 0.0],
                "median_pixel_share_of_chip_present_percent": 100.0 * float(present["pixels"].median()) / PIXELS_PER_CHIP if len(present) else 0.0,
                "mean_components_per_1k_bin_pixels_present": float((present["components"] * 1000.0 / present["pixels"]).mean()) if len(present) else 0.0,
                "median_largest_share_of_bin_percent": 100.0 * float((present["largest_pixels"] / present["pixels"]).median()) if len(present) else 0.0,
                "pixel_share_ge100_percent": 100.0 * int(g["pixels_ge100"].sum()) / pixels if pixels else 0.0,
                "pixel_share_ge500_percent": 100.0 * int(g["pixels_c4"].sum()) / pixels if pixels else 0.0,
                "pixel_share_ge1000_percent": 100.0 * int(g["pixels_ge1000"].sum()) / pixels if pixels else 0.0,
                "mean_local_sd3_mg_ha": float(g["local_sd3_sum"].sum() / pixels) if pixels else 0.0,
                "mean_local_sd5_mg_ha": float(g["local_sd5_sum"].sum() / pixels) if pixels else 0.0,
                "mean_local_sd9_mg_ha": float(g["local_sd9_sum"].sum() / pixels) if pixels else 0.0,
                "mean_local_sd15_mg_ha": float(g["local_sd15_sum"].sum() / pixels) if pixels else 0.0,
                "local_sd9_lt20_share_percent": 100.0 * int(g["local_sd9_lt20_pixels"].sum()) / pixels if pixels else 0.0,
                "local_sd3_lt20_share_percent": 100.0 * int(g["local_sd3_lt20_pixels"].sum()) / pixels if pixels else 0.0,
                "lisa_low_low_share_percent": 100.0 * int(g["lisa_low_low_pixels"].sum()) / pixels if pixels else 0.0,
                "lisa_same_sign_share_percent": 100.0 * int(g["lisa_same_sign_pixels"].sum()) / pixels if pixels else 0.0,
                "lisa_opposite_sign_share_percent": 100.0 * int(g["lisa_opposite_sign_pixels"].sum()) / pixels if pixels else 0.0,
            }
            for i in range(len(SIZE_BOUNDS)):
                row[f"component_share_class{i}_percent"] = 100.0 * int(g[f"components_c{i}"].sum()) / int(g["components"].sum()) if g["components"].sum() else 0.0
                row[f"pixel_share_class{i}_percent"] = 100.0 * int(g[f"pixels_c{i}"].sum()) / pixels if pixels else 0.0
            summary.append(row)
    return summary, chips_df


def null_summary(null_rows):
    import pandas as pd
    df = pd.DataFrame(null_rows)
    out = []
    for layout in ("observed", "shuffled"):
        for spec in BINS:
            bid, label = spec[0], spec[1]
            g = df[(df["layout"] == layout) & (df["bin_id"] == bid) & (df["pixels"] > 0)]
            out.append({
                "layout": layout, "bin_id": bid, "bin_label": label, "n_chip_layout_pairs": len(g),
                "mean_components_per_1k_bin_pixels": float((g["components"] * 1000.0 / g["pixels"]).mean()),
                "mean_pixel_share_ge100_percent": float((100.0 * g["pixels_ge100"] / g["pixels"]).mean()),
                "mean_pixel_share_ge500_percent": float((100.0 * g["pixels_c4"] / g["pixels"]).mean()),
                "mean_local_sd3_mg_ha": float((g["local_sd3_sum"] / g["pixels"]).mean()),
                "mean_local_sd9_mg_ha": float((g["local_sd9_sum"] / g["pixels"]).mean()),
                "moran_raw_mean": float(g["moran_raw"].mean()), "moran_log1p_mean": float(g["moran_log1p"].mean()),
            })
    return out


def discrete_bin_image(values):
    # Visual palette separates exact zero from positive 0–50 while keeping all values discrete.
    colors = ["#eeeeee", "#4c4c4c", "#440154", "#31688e", "#1fa187", "#55c667", "#b5de2b", "#f6d746", "#e66101"]
    codes = np.full(values.shape, 0, dtype=np.uint8)  # outside all listed categories (should be none)
    codes[values == 0] = 1
    codes[(values > 0) & (values < 50)] = 2
    for idx, (lo, hi) in enumerate(((50, 100), (100, 150), (150, 200), (200, 250), (250, 300)), start=3):
        codes[(values >= lo) & (values < hi)] = idx
    codes[values >= 300] = 8
    labels = ["other", "exact 0", "0<x<50", "50–<100", "100–<150", "150–<200", "200–<250", "250–<300", "300+"]
    cmap = ListedColormap(colors)
    return codes, cmap, labels


def cluster_size_image(values):
    # Codes 1..5 are the five size classes of connected components within 0<=y<100; 0 is outside.
    mask = (values >= 0) & (values < 100)
    labels, _ = ndimage.label(mask, structure=CONNECTIVITY_8)
    sizes = np.bincount(labels.ravel())
    comp_size = sizes[labels]
    codes = np.zeros(values.shape, dtype=np.uint8)
    for i, (lo, hi) in enumerate(SIZE_BOUNDS, start=1):
        codes[mask & (comp_size >= lo) & (comp_size < hi)] = i
    cmap = ListedColormap(["#e6e6e6", "#d73027", "#fc8d59", "#fee08b", "#91cf60", "#1a9850"])
    labels = ["outside 0–<100", *SIZE_LABELS]
    return codes, cmap, labels


def plot_examples(selected, label_dir, feature_dir, out_dir, stem, suptitle, extra):
    from plot_biomassters_stories import contrast, rgb_raw
    rgb_list = contrast([rgb_raw(Path(feature_dir) / f"{item['chip_id']}_S2_06.tif") for item in selected])
    fig, axes = plt.subplots(len(selected), 4, figsize=(17.5, 3.7 * len(selected)), layout="constrained")
    if len(selected) == 1:
        axes = axes[None, :]
    for row, item, rgb in zip(axes, selected, rgb_list):
        chip_id = item["chip_id"]
        with rasterio.open(Path(label_dir) / f"{chip_id}_agbm.tif") as src:
            values = src.read(1)
        chip_stats, bin_stats = analyze_array(values)
        b0_100 = next(r for r in bin_stats if r["bin_id"] == "b0_100")
        row[0].imshow(rgb)
        row[0].set_title(f"{chip_id}\nMarch Sentinel-2 RGB")
        im = row[1].imshow(values, cmap="viridis", vmin=0, vmax=300)
        fig.colorbar(im, ax=row[1], fraction=0.035, pad=0.02, extend="max", label="Mg/ha")
        row[1].set_title(f"Reference biomass · mean {chip_stats['mean_biomass']:.1f} Mg/ha\nexact 0: {100*chip_stats['zero_fraction']:.1f}%")
        codes, cmap, labels = discrete_bin_image(values)
        im = row[2].imshow(codes, cmap=cmap, vmin=-0.5, vmax=len(labels) - 0.5)
        cb = fig.colorbar(im, ax=row[2], ticks=range(len(labels)), fraction=0.04, pad=0.015)
        cb.ax.set_yticklabels(labels, fontsize=7)
        row[2].set_title(f"50-Mg/ha bins + exact 0 separate\n0–<100 pixels: {100*chip_stats['fraction_0_100']:.1f}%")
        codes, cmap, labels = cluster_size_image(values)
        im = row[3].imshow(codes, cmap=cmap, vmin=-0.5, vmax=len(labels) - 0.5)
        cb = fig.colorbar(im, ax=row[3], ticks=range(len(labels)), fraction=0.04, pad=0.015)
        cb.ax.set_yticklabels(labels, fontsize=7)
        share_large = 100.0 * b0_100["pixels_ge100"] / max(1, b0_100["pixels"])
        row[3].set_title(f"0–<100 patches (8-connected) by size\n{b0_100['components']} patches · {share_large:.1f}% in ≥1 ha patches")
        row[3].text(0.02, 0.02, f"Moran I(log) {chip_stats['moran_log1p']:.2f} · whole-chip mean local SD9 {chip_stats['local_sd9_mean']:.1f} Mg/ha",
                    transform=row[3].transAxes, fontsize=7.5, color="black",
                    bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=2))
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(suptitle, fontsize=15, fontweight="bold")
    fig.text(0.5, -0.012, "One reference map per chip (256×256 pixels, 10 m spacing; 1 pixel = 0.01 ha). 0–<100 patch sizes never merge pixels outside 0–<100 or across chips. " + extra,
             ha="center", fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_summary(summary, null_rows, out_dir, test_chip_count, null_chip_count, permutations):
    import numpy as np
    plt.rcParams.update({"font.size": 9})
    test = [r for r in summary if r["split"] == "test"]
    order = BINS[:7] + [BINS[9]]
    by_id = {r["bin_id"]: r for r in test}
    labels = [b[1].replace(" (original)", "*") for b in order]
    colors = ["#d73027", "#fc8d59", "#fee08b", "#91cf60", "#1a9850"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), layout="constrained")
    ax = axes[0, 0]
    left = np.zeros(len(order))
    for i, color in enumerate(colors):
        vals = np.array([by_id[b[0]][f"pixel_share_class{i}_percent"] for b in order])
        ax.barh(labels, vals, left=left, color=color, label=SIZE_LABELS[i], edgecolor="white", linewidth=0.4)
        left += vals
    ax.axhline(len(order) - 1.5, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 100); ax.invert_yaxis(); ax.set_xlabel("% of pixels within the bin in each patch-size class")
    ax.set_title("A. Where pixels of each bin sit (test reference maps)\n*0–<100 computed directly on its combined mask")
    ax.legend(fontsize=7, loc="lower left")

    ax = axes[0, 1]
    med = [by_id[b[0]]["median_components_per_chip_present"] for b in order]
    q25 = [by_id[b[0]]["q25_q75_components_per_chip_present"][0] for b in order]
    q75 = [by_id[b[0]]["q25_q75_components_per_chip_present"][1] for b in order]
    x = np.arange(len(order))
    ax.errorbar(x, med, yerr=[np.array(med) - np.array(q25), np.array(q75) - np.array(med)], fmt="o-", capsize=4, color="#2b6cb0")
    ax.axvline(len(order) - 1.5, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(x, labels, rotation=35, ha="right"); ax.set_ylabel("Connected patches per chip (median, IQR)")
    ax.set_title("B. How many patches per image?\nChips containing pixels of that bin; bins mask pixels")

    ax = axes[1, 0]
    sd3 = [by_id[b[0]]["mean_local_sd3_mg_ha"] for b in order]
    sd9 = [by_id[b[0]]["mean_local_sd9_mg_ha"] for b in order]
    w = 0.36
    ax.bar(x - w / 2, sd3, width=w, color="#2b6cb0", label="Local SD 3×3 (30 m window)")
    ax.bar(x + w / 2, sd9, width=w, color="#76b7b2", label="Local SD 9×9 (90 m window)")
    ax.axvline(len(order) - 1.5, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(x, labels, rotation=35, ha="right"); ax.set_ylabel("Mean local standard deviation (Mg/ha)")
    ax.set_title("C. Local biomass variability (windows include all biomass values)\nPixel-weighted within each bin")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ll = [by_id[b[0]]["lisa_low_low_share_percent"] for b in order]
    same = [by_id[b[0]]["lisa_same_sign_share_percent"] for b in order]
    ax.bar(x - w / 2, same, width=w, color="#1b9e77", label="Same-direction deviation (HH or LL)")
    ax.bar(x + w / 2, ll, width=w, color="#d95f02", alpha=0.85, label="Low–Low specifically (z<0, neighbor mean<mean)")
    ax.axvline(len(order) - 1.5, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(x, labels, rotation=35, ha="right"); ax.set_ylabel("% of pixels in the bin")
    ax.set_title("D. Local Moran (LISA) quadrant shares (relative to chip mean)\n4 rook neighbors; descriptive quadrants, no permutation filter")
    ax.legend(fontsize=7, loc="lower left")

    fig.suptitle(f"Spatial grouping of reference biomass · {test_chip_count:,} test chips (one reference map per chip)", fontsize=14, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"03_cluster_moran_variance_summary.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Histogram-preserving spatial shuffle benchmark.
    nr = {(r["layout"], r["bin_id"]): r for r in null_rows}
    norder = BINS[:7] + [BINS[9]]
    nlabels = [b[1].replace(" (original)", "*") for b in norder]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    x = np.arange(len(norder)); w = 0.36
    for ax, key, title, ylabel in (
        (axes[0], "mean_local_sd9_mg_ha", "Local SD in 9×9 neighborhoods (90 m)", "Mean local SD (Mg/ha)"),
        (axes[1], "mean_pixel_share_ge100_percent", "Pixels in connected patches ≥1 ha (≥100 pixels)", "Mean % of bin pixels per chip-layout"),
    ):
        obs = [nr[("observed", b[0])][key] for b in norder]
        shf = [nr[("shuffled", b[0])][key] for b in norder]
        ax.bar(x - w / 2, obs, width=w, color="#2166ac", label="Observed map positions")
        ax.bar(x + w / 2, shf, width=w, color="#b2182b", alpha=0.85, label="Same pixel values, randomly shuffled positions")
        ax.set_xticks(x, nlabels, rotation=35, ha="right"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle(f"Observed vs pixel-shuffled maps ({null_chip_count} test chips × {permutations} shuffles)\nMeans over chip-layout pairs containing the bin", fontsize=13, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"04_spatial_shuffle_benchmark.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def process_hist_chip(task):
    folder, cid = task
    with rasterio.open(Path(folder) / f"{cid}_agbm.tif") as src:
        a = src.read(1)
    # Bins of 1 Mg/ha width from 0 to 20,000; tail binned at index 20,001.
    idx = np.minimum(np.floor(a).astype(np.int64), 20000)
    return np.bincount(idx.ravel(), minlength=20001), int((a == 0).sum()), int(a.size)


def value_distribution(train_tasks, test_tasks, workers):
    result = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, tasks in (("train", train_tasks), ("test", test_tasks)):
            hist = np.zeros(20001, dtype=np.int64); exact0 = 0; total = 0
            for h, z, n in pool.map(process_hist_chip, tasks, chunksize=16):
                hist += h; exact0 += z; total += n
            result[name] = (hist, exact0, total)
    quantiles = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9, 100]
    out = {}
    for name, (hist, exact0, total) in result.items():
        cum = np.cumsum(hist)
        qs = {}
        for q in quantiles:
            target = (q / 100.0) * (total - 1)
            qs[str(q)] = float(np.searchsorted(cum, target))
        out[name] = {"pixel_count": total, "exact0_count": exact0, "exact0_percent": 100 * exact0 / total,
                     "quantiles_mg_ha_from_1mg_bins": qs,
                     "share_0_50_percent": 100 * float(hist[:50].sum()) / total,
                     "share_50_100_percent": 100 * float(hist[50:100].sum()) / total,
                     "share_0_100_percent": 100 * float(hist[:100].sum()) / total,
                     "share_above300_percent": 100 * float(hist[300:].sum()) / total}
    return out, result


def plot_distribution_scales(dist, dist_raw, summary, chips_df, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), layout="constrained")
    ax = axes[0, 0]
    # 10-Mg/ha bins from 0 to 300, 300–500 and 500+; overlay exact-zero count on first bar.
    labels = [f"{i}–{i+10}" for i in range(0, 300, 10)] + ["300–500", "500+"]
    x = np.arange(len(labels))
    test_hist = dist_raw["test"][0]
    vals = np.array([test_hist[i:i+10].sum() for i in range(0, 300, 10)] + [test_hist[300:500].sum(), test_hist[500:].sum()], dtype=float)
    pcts = 100 * vals / dist["test"]["pixel_count"]
    ax.bar(x, np.maximum(pcts, 1e-5), color="#4c78a8", alpha=0.85)
    exact_pct = dist["test"]["exact0_percent"]
    ax.bar(0, exact_pct, color="#222222", label=f"Exact 0 portion of first bar: {exact_pct:.1f}% of all pixels")
    ax.set_yscale("log"); ax.set_xticks(x[::3], [labels[i] for i in range(0, len(labels), 3)], rotation=45, ha="right")
    ax.set_ylabel("% of test pixels (log scale)"); ax.set_title("A. Pixel value distribution (10 Mg/ha bins; dark overlay = exact 0)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    grid = np.arange(1, 301)
    for split, color in (("train", "#4c78a8"), ("test", "#f58518")):
        hist = dist_raw[split][0]; cum = np.cumsum(hist[:300]) / dist[split]["pixel_count"] * 100
        ax.plot(grid, cum, color=color, linewidth=2, label=f"{split.capitalize()} chips")
        ax.scatter([0], [dist[split]["exact0_percent"]], color=color, zorder=4)
    ax.axvline(100, color="grey", linestyle=":", linewidth=1); ax.grid(alpha=0.2)
    ax.set_xlabel("Biomass threshold (Mg/ha; dots mark exact-zero share)")
    ax.set_ylabel("Cumulative % of pixels < threshold (1 Mg/ha bins)")
    ax.set_title("B. Cumulative biomass distribution (one reference map per chip)"); ax.legend()

    ax = axes[1, 0]
    test_sum = {r["bin_id"]: r for r in summary if r["split"] == "test"}
    sizes = [(3, 30), (5, 50), (9, 90), (15, 150)]
    for bid, label, color in (("exact0", "exact 0", "#333333"), ("pos0_50", "0<x<50 (positive)", "#440154"),
                              ("b50_100", "50–<100", "#31688e"), ("b150_200", "150–<200", "#35b779"), ("b250_300", "250–<300", "#e66101")):
        r = test_sum[bid]
        ys = [r[f"mean_local_sd{k}_mg_ha"] for k, _ in sizes]
        ax.plot([m for _, m in sizes], ys, marker="o", color=color, label=label)
    ax.set_xlabel("Neighborhood window side length (m)")
    ax.set_ylabel("Mean local SD (Mg/ha)"); ax.grid(alpha=0.2)
    ax.set_title("C. Local SD vs window size (pixel-weighted within each bin)")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    data = [chips_df[chips_df["split"] == "test"][col].values for col in ("moran_raw", "moran_log1p")]
    ax.boxplot(data, tick_labels=["Raw biomass", "log(1 + biomass)"], showfliers=False)
    ax.set_ylabel("Per-chip global Moran’s I (4 neighbors)")
    ax.set_title(f"D. Moran’s I across {len(data[0]):,} test chips\nMedian raw {float(np.median(data[0])):.2f}; log1p median {chips_df[chips_df['split']=='test']['moran_log1p'].median():.2f}")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"05_value_distribution_and_local_sd_scales.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.home() / "tessera-test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--null-chips", type=int, default=400)
    parser.add_argument("--permutations", type=int, default=2)
    args = parser.parse_args()
    out = args.output
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)

    root = args.project / "data"
    label_train = root / "biomassters_paper_01/train_agbm"
    label_test = root / "biomassters_paper_01/test_agbm"
    train_list = root / "biomassters_year_seasons_01/teacher/train_Data_list.csv"
    test_list = root / "biomassters_paper_01/test_Data_list.csv"
    train_ids, test_ids = read_ids(train_list), read_ids(test_list)
    tasks = [(c, "train", str(label_train)) for c in train_ids] + [(c, "test", str(label_test)) for c in test_ids]
    chip_rows, bin_rows = [], []
    print(f"Analyzing {len(train_ids)} train + {len(test_ids)} test unique reference maps on {args.workers} CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (chip, rows) in enumerate(pool.map(process_chip, tasks, chunksize=8), 1):
            chip_rows.append(chip); bin_rows.extend(rows)
            if done % 1000 == 0 or done == len(tasks):
                print(f"Reference maps: {done}/{len(tasks)}", flush=True)

    summary, chips_df = population_summary(chip_rows, bin_rows, ("train", "test"))
    write_csv(out / "population_summary.csv", summary)
    write_csv(out / "chip_global_spatial_metrics.csv", chip_rows)
    # Per-bin per-chip CSV gzipped to keep it compact.
    import pandas as pd
    pd.DataFrame(bin_rows).to_csv(out / "per_chip_per_bin_metrics.csv.gz", index=False)

    # Histogram-preserving spatial permutation benchmark on a fixed random sample of test chips.
    rng = np.random.default_rng(234)
    chosen_indices = sorted(rng.choice(len(test_ids), size=min(args.null_chips, len(test_ids)), replace=False).tolist())
    null_tasks = [(test_ids[i], str(label_test), int(i), args.permutations) for i in chosen_indices]
    null_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, chunk in enumerate(pool.map(process_null_chip, null_tasks, chunksize=2), 1):
            null_rows.extend(chunk)
            if done % 50 == 0 or done == len(null_tasks):
                print(f"Null sample maps: {done}/{len(null_tasks)}", flush=True)
    pd.DataFrame(null_rows).to_csv(out / "spatial_shuffle_per_chip_per_bin_metrics.csv.gz", index=False)
    nsummary = null_summary(null_rows)
    write_csv(out / "spatial_shuffle_summary.csv", nsummary)
    (out / "spatial_shuffle_summary.json").write_text(json.dumps(nsummary, indent=2) + "\n")
    (out / "population_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    dist_summary, dist_raw = value_distribution(
        [(str(label_train), cid) for cid in train_ids], [(str(label_test), cid) for cid in test_ids], args.workers
    )
    (out / "value_distribution.json").write_text(json.dumps(dist_summary, indent=2) + "\n")
    plot_distribution_scales(dist_summary, dist_raw, summary, pd.DataFrame(chip_rows), out)

    # Exact four maps in the referenced figure, in their original order.
    meta = json.loads((root / "biomassters_dataset_structure_02/metadata.json").read_text())
    four_ids = meta["example_chips"]
    four_items = [{"chip_id": cid} for cid in four_ids]
    test_chips = chips_df[chips_df["split"] == "test"].copy()
    frac = np.array([next(r["fraction_0_100"] for r in chip_rows if r["chip_id"] == cid and r["split"] == "test") for cid in test_ids])
    spectrum_ids = []
    for q in (0.05, 0.35, 0.75, 0.98):
        target = float(np.quantile(frac, q))
        order = np.argsort(np.abs(frac - target))
        cid = next(test_ids[i] for i in order if test_ids[i] not in spectrum_ids)
        spectrum_ids.append(cid)
    spectrum_items = [{"chip_id": cid} for cid in spectrum_ids]

    feature_train = root / "biomassters_paper_01/train_features"
    feature_test = root / "biomassters_paper_01/test_features"
    plot_examples(four_items, label_train, feature_train, out, "01_referenced_four_chips_spatial_structure",
                  "The four maps from biomassters_image_biomass_examples.png: patches, bins and local statistics",
                  "Example chips are the original mean-biomass-ranked examples, not a random test sample.")
    plot_examples(spectrum_items, label_test, feature_test, out, "02_test_examples_low_biomass_spectrum",
                  "Test examples spanning the 5th, 35th, 75th and 98th percentiles of chip 0–<100 pixel share",
                  "Selected from held-out test chips to show maps with very little through very much low biomass.")
    plot_summary(summary, nsummary, out, len(test_ids), len(null_tasks), args.permutations)

    # Compact exact summary metrics for the four referenced maps.
    four_summary = []
    for cid in four_ids:
        chip, rows = analyze_array(rasterio.open(label_train / f"{cid}_agbm.tif").read(1))
        b = {r["bin_id"]: r for r in rows}
        four_summary.append({
            "chip_id": cid, "mean_biomass": chip["mean_biomass"], "exact0_percent": 100 * chip["zero_fraction"],
            "fraction_0_100_percent": 100 * chip["fraction_0_100"],
            "b0_100_components": b["b0_100"]["components"],
            "b0_100_pixel_share_in_ge100px_patches_percent": 100.0 * b["b0_100"]["pixels_ge100"] / max(1, b["b0_100"]["pixels"]),
            "b0_100_largest_patch_share_percent": 100.0 * b["b0_100"]["largest_pixels"] / max(1, b["b0_100"]["pixels"]),
            "b0_100_mean_local_sd9_mg_ha": b["b0_100"]["local_sd9_sum"] / max(1, b["b0_100"]["pixels"]),
            "b0_100_pixels_in_1_to_9px_components_percent": 100.0 * b["b0_100"]["pixels_c0"] / max(1, b["b0_100"]["pixels"]),
            "b0_50_pixel_share_percent": 100 * b["b0_50"]["pixels"] / PIXELS_PER_CHIP,
            "moran_raw": chip["moran_raw"], "moran_log1p": chip["moran_log1p"], "local_sd3_mean": chip["local_sd3_mean"],
        })
    write_csv(out / "referenced_four_chips_summary.csv", four_summary)

    meta_out = {
        "seed": 234, "connectivity": 8, "pixel_size_m": 10, "pixel_area_ha": PIXEL_HA,
        "train_chips": len(train_ids), "test_chips": len(test_ids), "one_map_per_chip": True,
        "primary_bins": [b[1] for b in BINS[:7]], "special_diagnostic_bins": [b[1] for b in BINS[7:]],
        "size_class_bounds_pixels": SIZE_BOUNDS, "size_class_labels": SIZE_LABELS,
        "moran_weights": "4-neighbor rook binary weights (equal 10m spacing), global I on raw and log1p biomass",
        "lisa": "4-neighbor rook weights; descriptive quadrants of standardized value z and averaged neighbor lag z; no permutation significance filter",
        "local_sd": "population SD over valid pixels in 3x3 (30m), 5x5 (50m), 9x9 (90m) and 15x15 (150m) windows, border windows use available neighbors",
        "value_distribution": dist_summary,
        "spatial_shuffle_null": {"sampled_test_chips": len(null_tasks), "permutations_per_chip": args.permutations,
                                 "method": "random permutation of pixel positions within each chip, preserving its exact biomass histogram",
                                 "summary_weighting": "unweighted mean over chip-layout pairs containing the bin; population bin pixel shares and mean local SD are pixel-weighted"},
        "referenced_four_chip_ids": four_ids, "low_fraction_spectrum_test_ids": spectrum_ids,
        "global_test_moran_raw_median": float(chips_df[chips_df["split"] == "test"]["moran_raw"].median()),
        "global_test_moran_log1p_median": float(chips_df[chips_df["split"] == "test"]["moran_log1p"].median()),
    }
    (out / "metadata.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(json.dumps({k: meta_out[k] for k in ("global_test_moran_raw_median", "global_test_moran_log1p_median")}, indent=2), flush=True)
    print(f"Saved spatial analysis to {out}", flush=True)


if __name__ == "__main__":
    main()
