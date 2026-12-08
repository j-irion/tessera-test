"""Plot continuous pairwise feature and biomass differences without bins."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_biomassters_regression_alternatives import MODELS, ROOT, SOURCE

OUTPUT = ROOT / "biomassters_continuous_pairs_01"


def sample_pairs(n, count, seed=234):
    if n < 2 or count < 1:
        raise ValueError("Need at least two chips and one pair")
    rng = np.random.default_rng(seed)
    left = rng.integers(0, n, count)
    right = rng.integers(0, n-1, count)
    right += right >= left
    return left, right


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    with np.load(SOURCE / "labels.npz", allow_pickle=False) as data:
        y = data["means"][data["selected_indices"]]
    if not np.isfinite(y).all():
        raise ValueError("Non-finite reference biomass")
    left, right = sample_pairs(len(y), 15000)
    biomass_diff = np.abs(y[left] - y[right])
    distances = {}
    for name in MODELS:
        with np.load(SOURCE / f"{name}_features.npz", allow_pickle=False) as data:
            x = data["features"].copy()
        if len(x) != len(y) or not np.isfinite(x).all():
            raise ValueError(f"Invalid or mismatched features for {name}")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError(f"Zero feature vector for {name}")
        x /= norms
        distances[name] = np.maximum(0, 1 - np.einsum("ij,ij->i", x[left], x[right]))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained", sharex=True, sharey=True)
    xmax = max(d.max() for d in distances.values()) * 1.03
    ymax = float(biomass_diff.max()) * 1.03
    for ax, (name, (title, color)) in zip(axes, MODELS.items()):
        ax.scatter(distances[name], biomass_diff, color=color, s=4, alpha=0.11, linewidths=0, rasterized=True)
        ax.set(title=title, xlabel="Cosine distance between pretrained chip features", xlim=(0, xmax), ylim=(0, ymax))
    axes[0].set_ylabel("Absolute difference in mean chip biomass (Mg/ha)")
    fig.suptitle("Continuous feature distance versus biomass difference", fontsize=14, fontweight="bold")
    fig.text(0.5, -0.02, "15,000 random pairs of the same 1,000 training chips · each dot is one pair · no biomass or distance bins", ha="center", fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / f"biomassters_continuous_pairs.{suffix}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
