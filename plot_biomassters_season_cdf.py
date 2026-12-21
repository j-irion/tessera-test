"""Reference-pixel biomass CDFs for seasonal chip availability."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from plot_biomassters_setup import TRACKER, MANIFESTS, SEASONS, load_ids, monthly_counts

ROOT = Path.home() / "tessera-test"
DATA = ROOT / "data/biomassters_timeseries_01"
OUTPUT = ROOT / "data/biomassters_season_cdf_01"
N_BINS = 251  # 2 Mg/ha bins up to 500, plus overflow.


def pixel_histogram(image):
    if image.shape != (256, 256) or not np.isfinite(image).all() or np.any(image < 0):
        raise ValueError("Invalid biomass map")
    indices = np.minimum((image / 2).astype(np.int32), N_BINS - 1)
    return np.bincount(indices.ravel(), minlength=N_BINS)


def seasonal_members(ids, observed):
    return {s: {season: {chip for chip, m in observed[s] if m in months}
                for season, months in SEASONS.items()} for s in ids}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    ids = load_ids()
    with TRACKER.open(newline="") as f:
        counts, cloudy, observed = monthly_counts(csv.DictReader(f), ids)
    coverage = json.loads((MANIFESTS / "coverage.json").read_text())["splits"]
    members = seasonal_members(ids, observed)
    for s in ("train", "test"):
        if sum(counts[s]) != coverage[s]["observations"]:
            raise ValueError(f"Observation count mismatch: {s}")
        for season in SEASONS:
            if len(members[s][season]) != coverage[s]["seasons"][season]["chips"]:
                raise ValueError(f"Chip count mismatch: {s}/{season}")
    hist = {s: {key: np.zeros(N_BINS, dtype=np.int64) for key in ("all", *SEASONS)} for s in ("train", "test")}
    for s in hist:
        folder = DATA / ("train_agbm" if s == "train" else "test_agbm")
        for i, chip in enumerate(sorted(ids[s]), 1):
            with rasterio.open(folder / f"{chip}_agbm.tif") as src:
                image = src.read(1, masked=True)
                if np.ma.getmaskarray(image).any():
                    raise ValueError(f"Masked biomass reference: {chip}")
                h = pixel_histogram(image.data)
            hist[s]["all"] += h
            for season in SEASONS:
                if chip in members[s][season]: hist[s][season] += h
            if i % 1000 == 0 or i == len(ids[s]): print(f"Biomass {s}: {i}/{len(ids[s])}", flush=True)
    for s in hist:
        for key in hist[s]:
            n = len(ids[s]) if key == "all" else len(members[s][key])
            if int(hist[s][key].sum()) != n * 256 * 256:
                raise ValueError(f"Pixel count mismatch: {s}/{key}")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(OUTPUT / "histograms.npz", **{f"{s}_{k}": v for s in hist for k, v in hist[s].items()})
    summary = {"threshold_step_mg_ha": 2, "pixel_definition": "All reference pixels including zero; CDF is P(biomass < x).", "sample": "Full train and test chips; one reference map per chip.",
        "chip_counts": {s: {"all": len(ids[s]), **{season: len(members[s][season]) for season in SEASONS}} for s in hist}}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    x = np.arange(2, 502, 2)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.2), sharex=True, sharey=True, layout="constrained")
    for ax, season in zip(axes.flat, ("winter", "spring", "summer", "autumn")):
        for s, color in (("train", "#0072b2"), ("test", "#009e73")):
            for k, ls, lw in (("all", "--", 1.4), (season, "-", 2)):
                h = hist[s][k]; y = np.cumsum(h[:-1]) / h.sum() * 100
                ax.plot(x, y, color=color, ls=ls, lw=lw, label=f"{s.title()} {'overall' if k == 'all' else season}")
        ax.set_title(season.title()); ax.set_xlim(0, 300); ax.set_ylim(0, 102); ax.grid(alpha=.22)
    axes[0, 0].legend(fontsize=7, loc="lower right")
    for ax in axes[-1, :]: ax.set_xlabel("Reference pixel biomass (Mg/ha)")
    for ax in axes[:, 0]: ax.set_ylabel("Pixels with biomass < x (%)")
    fig.savefig(OUTPUT / "biomassters_season_biomass_cdf.pdf"); plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__": main()
