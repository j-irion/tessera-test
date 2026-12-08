"""CPU-only exploratory plots of biomass and pretrained chip feature geometry."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.home() / "tessera-test/data"
SOURCE = ROOT / "biomassters_embedding_visualization_01"
OUTPUT = ROOT / "biomassters_embedding_alternatives_01"
MODELS = {"ssl4eo": ("SSL4EO", "#3478a1"), "dofa": ("DOFA", "#e68b36"),
          "terramind": ("TerraMind", "#4b9672")}


def neighbors(features, k):
    if features.ndim != 2 or not np.isfinite(features).all() or not 1 <= k < len(features):
        raise ValueError("Invalid feature matrix or neighbor count")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero feature vector")
    normalized = features / norms
    distance = 1 - normalized @ normalized.T
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1)[:, :k]


def neighbor_matrix(labels, index, edges):
    classes = np.clip(np.digitize(labels, edges[1:-1]), 0, len(edges)-2)
    counts = np.zeros((len(edges)-1, len(edges)-1), dtype=np.int64)
    np.add.at(counts, (np.repeat(classes, index.shape[1]), classes[index].ravel()), 1)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0), np.bincount(classes, minlength=len(edges)-1)


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}", flush=True)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    with np.load(SOURCE / "labels.npz", allow_pickle=False) as data:
        all_labels = data["means"].copy(); chosen = data["selected_indices"].copy()
    y = all_labels[chosen]
    if len(y) <= 100 or not np.isfinite(y).all():
        raise ValueError("Expected at least 101 finite training-chip means")
    features, indices = {}, {}
    for name in MODELS:
        with np.load(SOURCE / f"{name}_features.npz", allow_pickle=False) as data:
            x = data["features"].copy()
        if len(x) != len(y):
            raise ValueError(f"Sample count mismatch for {name}")
        features[name] = x
        indices[name] = neighbors(x, 100)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    baselines = {}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained", sharex=True, sharey=True)
    limit = float(np.ceil(max(y.max(), *(y[indices[m][:, :10]].mean(axis=1).max() for m in MODELS))/25)*25)
    for ax, (name, (title, color)) in zip(axes, MODELS.items()):
        pred = y[indices[name][:, :10]].mean(axis=1)
        rmse = float(np.sqrt(np.mean((pred-y)**2)))
        baselines[name] = {"knn_10_loo_rmse": rmse}
        ax.scatter(y, pred, s=10, alpha=0.28, color=color, linewidths=0, rasterized=True)
        ax.plot([0, limit], [0, limit], linestyle="--", color="#4a4a4a", linewidth=1)
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Reference mean biomass per chip (Mg/ha)", title=f"{title}\n10-neighbor proxy RMSE: {rmse:.1f} Mg/ha")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Mean biomass of 10 nearest other chips (Mg/ha)")
    fig.suptitle("Do nearby pretrained features have similar biomass?", fontsize=14, fontweight="bold")
    fig.text(0.5, -0.02, "1,000 training chips · leave-one-chip-out neighbors · points are NOT the teachers' biomass predictions", ha="center", fontsize=9)
    save(fig, "biomassters_knn_regression")

    edges = np.array([0, 25, 50, 75, 100, 125, np.inf]); names = ["0–25", "25–50", "50–75", "75–100", "100–125", "125+"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained", sharex=True, sharey=True)
    for ax, (name, (title, _)) in zip(axes, MODELS.items()):
        matrix, counts = neighbor_matrix(y, indices[name][:, :10], edges)
        im = ax.imshow(matrix * 100, vmin=0, vmax=100, cmap="Blues", aspect="equal")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value*100:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if value > .55 else "#222222")
        ax.set_title(title); ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), [f"{n} (n={c})" for n, c in zip(names, counts)])
        ax.set_xlabel("Neighbor reference biomass range (Mg/ha)")
    axes[0].set_ylabel("Query reference biomass range (Mg/ha)")
    fig.colorbar(im, ax=axes, label="Neighbors in range (%)", shrink=0.85)
    fig.suptitle("Biomass composition of feature-space neighborhoods", fontsize=14, fontweight="bold")
    fig.text(0.5, -0.035, "Same 1,000 training chips; 10 nearest other chips per query · each row sums to 100%", ha="center", fontsize=9)
    save(fig, "biomassters_neighborhood_heatmaps")

    rng = np.random.default_rng(234)
    left = rng.integers(0, len(y), 100_000); right = rng.integers(0, len(y)-1, 100_000)
    right += right >= left
    differences = np.abs(y[left] - y[right])
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for name, (title, color) in MODELS.items():
        x = features[name]; x = x / np.linalg.norm(x, axis=1, keepdims=True)
        dist = 1 - np.einsum("ij,ij->i", x[left], x[right])
        groups = np.array_split(np.argsort(dist), 10)
        means = [float(differences[g].mean()) for g in groups]
        baselines[name]["pair_distance_decile_mean_absolute_differences"] = means
        ax.plot(np.arange(1, 11), means, marker="o", markersize=4, color=color, label=title)
    ax.axhline(differences.mean(), color="#666666", linestyle="--", linewidth=1, label="All sampled pairs")
    ax.set(xlabel="Feature-distance decile (1 = most similar; 10 = least similar)",
           ylabel="Mean absolute difference in chip biomass (Mg/ha)", xticks=np.arange(1, 11),
           title="Does feature similarity track biomass similarity?")
    ax.legend(frameon=False, ncol=2)
    fig.text(0.5, -0.02, "100,000 identical random pairs of the 1,000 training chips · distance quantiles computed separately per model", ha="center", fontsize=8)
    save(fig, "biomassters_feature_biomass_similarity")
    (OUTPUT / "metrics.json").write_text(json.dumps({"sample_chips": len(y), "models": baselines}, indent=2) + "\n")
    print(f"Saved all alternatives to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
