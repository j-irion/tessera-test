"""Redesign saved seasonal CDF and UMAP figures without recomputing features."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.home() / "tessera-test"
CDF_SOURCE = ROOT / "results/biomassters_season_cdf_01"
UMAP_SOURCE = ROOT / "results/biomassters_season_umap_01"
OUTPUT = ROOT / "data/biomassters_seasonal_figures_02"
SEASONS = ("winter", "spring", "summer", "autumn")
COLORS = {"winter": "#0072b2", "spring": "#009e73", "summer": "#e69f00", "autumn": "#cc79a7"}
SEED = 234


def cdf(hist):
    if hist.ndim != 1 or len(hist) < 2 or hist.sum() <= 0 or np.any(hist < 0):
        raise ValueError("Invalid histogram")
    return np.cumsum(hist[:-1]) / hist.sum() * 100


def validate_umap(projection, rows):
    if projection.shape != (len(rows), 2) or not np.isfinite(projection).all():
        raise ValueError("Invalid UMAP coordinates")
    splits = {s: {r["chip_id"] for r in rows if r["split"] == s} for s in ("train", "test")}
    if splits["train"] & splits["test"] or any(len(v) != 150 for v in splits.values()):
        raise ValueError("Expected 150 disjoint chips per split")
    for split, chips in splits.items():
        for chip in chips:
            seasons = [r["season"] for r in rows if r["split"] == split and r["chip_id"] == chip]
            if sorted(seasons) != sorted(SEASONS):
                raise ValueError(f"Chip does not have one image per season: {chip}")


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    with np.load(CDF_SOURCE / "histograms.npz", allow_pickle=False) as saved:
        hist = {key: saved[key].copy() for key in saved.files}
    x = np.arange(2, 502, 2)
    curves = {key: cdf(value) for key, value in hist.items()}
    fig = plt.figure(figsize=(13.2, 3.8), layout="constrained")
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for split, color in (("train", "#0072b2"), ("test", "#d55e00")):
        axes[0].plot(x, curves[f"{split}_all"], lw=2.2, color=color, label=split.title())
    axes[0].set(title="All chips: train vs. test", xlabel="Reference pixel biomass (Mg/ha)", ylabel="Pixels with biomass < x (%)")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].plot(x, curves["train_all"], color="#333333", ls="--", lw=2, label="Overall")
    for season in SEASONS:
        axes[1].plot(x, curves[f"train_{season}"], color=COLORS[season], lw=1.8, label=season.title())
    axes[1].set(title="Training: seasonal availability", xlabel="Reference pixel biomass (Mg/ha)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    for season in SEASONS:
        delta = curves[f"train_{season}"] - curves["train_all"]
        axes[2].plot(x, delta, color=COLORS[season], lw=2, label=season.title())
    axes[2].axhline(0, color="#333333", lw=1)
    axes[2].plot(x, np.zeros_like(x), color="#d55e00", ls=":", lw=2.5, label="Test: every season")
    axes[2].set(title="Seasonal CDF minus overall", xlabel="Reference pixel biomass (Mg/ha)", ylabel="Difference (percentage points)")
    axes[2].legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes[:2]: ax.set(xlim=(0, 300), ylim=(0, 102))
    axes[2].set_xlim(0, 300); axes[2].set_ylim(-1.05, 1.05)
    for ax in axes: ax.grid(alpha=.22)
    fig.savefig(OUTPUT / "biomassters_season_biomass_cdf_redesigned.pdf"); plt.close(fig)

    projection = np.load(UMAP_SOURCE / "umap.npy", allow_pickle=False)
    rows = json.loads((UMAP_SOURCE / "observations.json").read_text())
    validate_umap(projection, rows)
    split = np.asarray([r["split"] for r in rows]); season = np.asarray([r["season"] for r in rows])
    rng = np.random.default_rng(SEED)
    fig = plt.figure(figsize=(12, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    overall = fig.add_subplot(grid[:, 0])
    season_axes = [fig.add_subplot(grid[i, j]) for i, j in ((0, 1), (0, 2), (1, 1), (1, 2))]
    markers = dict(zip(SEASONS, ("o", "^", "s", "D")))
    for s in SEASONS:
        idx = rng.permutation(np.flatnonzero(season == s))
        overall.scatter(*projection[idx].T, s=12, c=COLORS[s], marker=markers[s], alpha=.72, linewidths=0, label=s.title(), rasterized=True)
    overall.set_title("All sampled seasons"); overall.legend(frameon=False, fontsize=9, loc="best")
    for ax, s in zip(season_axes, SEASONS):
        ax.scatter(*projection.T, s=3, c="#dddddd", alpha=.25, linewidths=0, rasterized=True)
        for group, color, marker in (("train", "#0072b2", "o"), ("test", "#d55e00", "^")):
            idx = rng.permutation(np.flatnonzero((season == s) & (split == group)))
            ax.scatter(*projection[idx].T, s=19, c=color, marker=marker, alpha=.78, linewidths=0, label=group.title(), rasterized=True)
        ax.set_title(s.title())
    for ax in [overall, *season_axes]:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values(): spine.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color="#0072b2", label="Train"),
               plt.Line2D([], [], marker="^", ls="", color="#d55e00", label="Test")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.savefig(OUTPUT / "biomassters_season_terramind_umap_redesigned.pdf"); plt.close(fig)
    stats = {"max_absolute_cdf_difference_percentage_points": {
        "train_vs_test": float(np.max(np.abs(curves["train_all"] - curves["test_all"]))),
        **{f"train_{s}_vs_overall": float(np.max(np.abs(curves[f"train_{s}"] - curves["train_all"]))) for s in SEASONS},
        **{f"test_{s}_vs_overall": float(np.max(np.abs(curves[f"test_{s}"] - curves["test_all"]))) for s in SEASONS}},
        "umap": "Saved joint projection unchanged; blue circles=train, orange triangles=test; seasonal colors and shapes in overall panel.",
        "cdf": "Three panels: full train/test, train overall/seasonal CDFs, and seasonal-minus-overall differences including zero-valued test differences."}
    (OUTPUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__": main()
