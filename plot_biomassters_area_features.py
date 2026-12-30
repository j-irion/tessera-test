"""Continuous validation-area embedding, neighbor and vegetation-index plots."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap

ROOT = Path.home() / "tessera-test/data"
SOURCE = ROOT / "biomassters_area_features_01"
OUTPUT = ROOT / "biomassters_area_figures_02"
MODELS = (("ssl4eo", "SSL4EO"), ("dofa", "DOFA"), ("terramind", "TerraMind"))
SEED = 234


def cross_chip_neighbors(features, chips, k):
    n = len(features)
    if features.ndim != 2 or len(chips) != n or not (1 <= k < n):
        raise ValueError("Invalid features, chip identifiers or k")
    if not np.isfinite(features).all() or np.any(np.linalg.norm(features, axis=1) == 0):
        raise ValueError("Features must be finite and nonzero")
    if n - max(np.unique(chips, return_counts=True)[1]) < k:
        raise ValueError("Not enough areas from other chips")
    x = features / np.linalg.norm(features, axis=1, keepdims=True)
    similarity = x @ x.T
    similarity[chips[:, None] == chips[None, :]] = -np.inf
    indices = np.argpartition(-similarity, k-1, axis=1)[:, :k]
    scores = np.take_along_axis(similarity, indices, axis=1)
    return np.take_along_axis(indices, np.argsort(-scores, axis=1), axis=1)


def random_cross_chip(chips, k, seed):
    rng = np.random.default_rng(seed); chips = np.asarray(chips); n = len(chips)
    if len(np.unique(chips)) < 2 or k < 1:
        raise ValueError("Need at least two chips and one neighbor")
    indices = rng.integers(n, size=(n, k))
    invalid = chips[indices] == chips[:, None]
    while invalid.any():
        indices[invalid] = rng.integers(n, size=int(invalid.sum()))
        invalid = chips[indices] == chips[:, None]
    return indices


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}", flush=True)


def main():
    global SOURCE, OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    SOURCE, OUTPUT = args.source, args.output
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not (SOURCE / "metadata.json").is_file():
        raise FileNotFoundError("Area extraction is incomplete")
    with np.load(SOURCE / "areas.npz", allow_pickle=False) as d:
        biomass, ndvi, chips = (d[k].copy() for k in ("biomass", "ndvi", "area_chip_index"))
    if not np.isfinite(biomass).all() or len(biomass) != len(chips):
        raise ValueError("Invalid area references")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    order = np.random.default_rng(SEED).permutation(len(biomass)); upper = float(np.quantile(biomass, .99))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.7), layout="constrained")
    results = {}
    rand = random_cross_chip(chips, 50, SEED)
    baseline = float(np.mean(np.abs(biomass[:, None] - biomass[rand])))
    for j, (name, title) in enumerate(MODELS):
        results[name] = {}
        for i, stage in enumerate(("pretrained", "finetuned")):
            with np.load(SOURCE / f"{name}_{stage}.npz", allow_pickle=False) as d:
                x = d["features"].copy()
            if len(x) != len(biomass):
                raise ValueError(f"Mismatched {name} {stage} features")
            print(f"Computing {name} {stage} area neighbors", flush=True)
            near = cross_chip_neighbors(x, chips, 50)
            curve = np.mean(np.abs(biomass[:, None] - biomass[near]), axis=0)
            results[name][stage] = curve.tolist()
            print(f"Computing {name} {stage} UMAP", flush=True)
            projection = umap.UMAP(n_neighbors=15, min_dist=.1, metric="cosine", random_state=SEED, n_jobs=1).fit_transform(x)
            np.save(OUTPUT / f"{name}_{stage}_umap.npy", projection)
            ax = axes[i, j]
            sc = ax.scatter(projection[order, 0], projection[order, 1], c=biomass[order], cmap="viridis",
                            vmin=0, vmax=upper, s=5, alpha=.7, linewidths=0, rasterized=True)
            ax.set_title(f"{title} · {'pretrained' if i == 0 else 'fine-tuned'}")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
    fig.colorbar(sc, ax=axes, label="Mean reference biomass per area (Mg/ha)", extend="max", shrink=.7)
    fig.suptitle("BioMassters: validation-area feature spaces", fontsize=14, fontweight="bold")
    fig.text(.5, -.02, f"200 March validation chips · 16 feature-grid areas per chip · color capped at sampled 99th percentile ({upper:.1f} Mg/ha)\nUMAP fitted separately in each panel; area features may include context beyond their nominal grid cell", ha="center", fontsize=8)
    save(fig, "biomassters_area_feature_umap")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained", sharey=True)
    for ax, (name, title) in zip(axes, MODELS):
        ranks = np.arange(1, 51)
        ax.plot(ranks, results[name]["pretrained"], label="Pretrained", color="#4c7899", linewidth=2)
        ax.plot(ranks, results[name]["finetuned"], label="Fine-tuned", color="#d3893a", linewidth=2)
        ax.axhline(baseline, color="#555555", linestyle="--", linewidth=1.5, label="Random other chip")
        ax.set(title=title, xlabel="Neighbor rank (1 = closest features)", ylim=(0, None))
    axes[0].set_ylabel("Mean absolute biomass difference (Mg/ha)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Do similar features have similar biomass?", fontsize=14, fontweight="bold")
    fig.text(.5, -.04, "Same 3,200 validation areas; neighbors must come from another chip · continuous references, no biomass classes\nRandom baseline pairs each area with 50 randomly sampled areas from other chips · fine-tuned checkpoints selected using validation", ha="center", fontsize=8)
    save(fig, "biomassters_area_neighbors_vs_random")

    valid = np.isfinite(ndvi) & (ndvi >= -1) & (ndvi <= 1)
    limit = float(np.quantile(biomass, .999))
    fig, ax = plt.subplots(figsize=(7.1, 5), layout="constrained")
    ax.scatter(ndvi[valid], biomass[valid], s=7, alpha=.25, color="#548a68", linewidths=0, rasterized=True)
    xlim = (max(-1, float(ndvi[valid].min()) - .03), min(1, float(ndvi[valid].max()) + .03))
    ax.set(xlabel="March NDVI from mean red and near-infrared reflectance", ylabel="Mean reference biomass per area (Mg/ha)",
           title="Vegetation index and biomass", xlim=xlim, ylim=(0, limit))
    fig.text(.5, -.03, f"{valid.sum():,} valid areas · x-axis covers observed NDVI · y-axis ends at sampled biomass 99.9th percentile ({limit:.1f} Mg/ha)\n200 validation chips · 16 areas per chip · no cloud or snow masking · not a biomass prediction", ha="center", fontsize=8)
    save(fig, "biomassters_area_ndvi_vs_biomass")
    (OUTPUT / "metrics.json").write_text(json.dumps({"random_mean_absolute_difference": baseline,
        "area_count": len(biomass), "valid_ndvi_count": int(valid.sum()), "mean_absolute_difference_by_neighbor_rank": results}, indent=2) + "\n")
    print(f"Saved plots in {OUTPUT}; random difference {baseline:.2f} Mg/ha", flush=True)


if __name__ == "__main__":
    main()
