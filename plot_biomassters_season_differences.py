"""Visualize seasonal teacher errors and paired annual-encoder feature changes."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.home() / "tessera-test"
RESULTS = ROOT / "results/biomassters_year_seasons_eval_01/results.json"
FEATURES = ROOT / "data/biomassters_season_umap_01/features.npz"
OBSERVATIONS = ROOT / "results/biomassters_season_umap_01/observations.json"
OUTPUT = ROOT / "data/biomassters_season_differences_01"
SEASONS = ("winter", "spring", "summer", "autumn")
COLORS = {"winter": "#d55e00", "spring": "#0072b2", "summer": "#009e73", "autumn": "#cc79a7"}


def paired_distances(features, rows):
    if features.ndim != 2 or len(features) != len(rows) or not np.isfinite(features).all():
        raise ValueError("Invalid feature matrix")
    chips = {}
    for i, row in enumerate(rows):
        if row["split"] != "test": continue
        chip, season = row["chip_id"], row["season"]
        if season not in SEASONS or season in chips.setdefault(chip, {}):
            raise ValueError(f"Invalid or duplicate season for {chip}")
        chips[chip][season] = features[i].astype(np.float64)
    if len(chips) != 150 or any(set(v) != set(SEASONS) for v in chips.values()):
        raise ValueError("Expected 150 held-out chips with one image per season")
    result = {}
    for season in ("winter", "summer", "autumn"):
        distances = []
        for chip in sorted(chips):
            spring, other = chips[chip]["spring"], chips[chip][season]
            norm = np.linalg.norm(spring) * np.linalg.norm(other)
            if norm <= 0: raise ValueError(f"Zero feature vector: {chip}")
            distances.append(float(np.clip(1 - np.dot(spring, other) / norm, 0, 2)))
        result[season] = np.asarray(distances)
    return result


def main():
    global RESULTS, FEATURES, OBSERVATIONS, OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--observations", type=Path, default=OBSERVATIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    RESULTS, FEATURES, OBSERVATIONS, OUTPUT = args.results, args.features, args.observations, args.output
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    saved = json.loads(RESULTS.read_text())["results"]
    overall = np.asarray([saved[f"teacher_{s}"]["pooled_pixel_rmse"] for s in SEASONS])
    bins = np.asarray([saved[f"teacher_{s}"]["bin_rmse"] for s in SEASONS])
    if overall.shape != (4,) or bins.shape != (4, 4) or not np.isfinite(bins).all():
        raise ValueError("Invalid teacher RMSE values")
    if any(saved[f"teacher_{s}"]["chip_count"] != 2773 for s in SEASONS):
        raise ValueError("Unexpected test chip count")
    source_rows = FEATURES.parent / "observations.json"
    if source_rows.read_bytes() != OBSERVATIONS.read_bytes():
        raise ValueError("Saved feature observation order differs from archived manifest")
    rows = json.loads(OBSERVATIONS.read_text())
    with np.load(FEATURES, allow_pickle=False) as data: features = data["features"].copy()
    distances = paired_distances(features, rows)
    if any(np.any(a <= 0) for a in distances.values()):
        raise ValueError("Feature distances must be positive for the logarithmic plot")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained", gridspec_kw={"width_ratios": [1, 1.65]})
    x = np.arange(4)
    axes[0].bar(x, overall, color=[COLORS[s] for s in SEASONS], width=.68)
    for i, value in enumerate(overall): axes[0].text(i, value + .7, f"{value:.2f}", ha="center", fontsize=9)
    axes[0].set(xticks=x, xticklabels=[s.title() for s in SEASONS], ylim=(0, max(overall)*1.22), ylabel="Pooled pixel RMSE (Mg/ha)", title="Overall")
    for i, season in enumerate(SEASONS):
        axes[1].plot(x, bins[i], "o-", color=COLORS[season], lw=2, ms=5, label=season.title())
    axes[1].set(xticks=x, xticklabels=["0–<100", "100–<200", "200–<300", "300+"], ylabel="Pooled pixel RMSE (Mg/ha)", xlabel="Reference biomass bin (Mg/ha)", title="By reference biomass")
    axes[1].legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    for ax in axes: ax.grid(axis="y", alpha=.22); ax.set_axisbelow(True)
    fig.savefig(OUTPUT / "biomassters_season_teacher_rmse.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 3.9), layout="constrained")
    rng = np.random.default_rng(234); order = ("winter", "summer", "autumn")
    for i, season in enumerate(order):
        a = distances[season]
        jitter = rng.uniform(-.13, .13, len(a))
        ax.scatter(np.full(len(a), i) + jitter, a, color=COLORS[season], alpha=.3, s=12, linewidths=0, rasterized=True)
        q10, q25, median, q75, q90 = np.quantile(a, [.1, .25, .5, .75, .9])
        ax.plot([i, i], [q10, q90], color="black", lw=1.5)
        ax.plot([i, i], [q25, q75], color="black", lw=5)
        ax.scatter([i], [median], marker="_", s=260, linewidths=2, color="white", zorder=4)
        ax.text(i + .17, median, f"{median:.4f}", va="center", fontsize=9)
    ax.set_yscale("log"); ax.set_xticks(range(3), ["Winter–spring", "Summer–spring", "Autumn–spring"])
    ax.set_ylabel("Same-chip cosine distance (log scale)"); ax.set_xlabel("Compared with the same chip in spring")
    ax.grid(axis="y", which="major", alpha=.22); ax.set_axisbelow(True)
    fig.savefig(OUTPUT / "biomassters_season_feature_distances.pdf"); plt.close(fig)
    stats = {"teacher_overall_rmse": dict(zip(SEASONS, overall.tolist())),
        "teacher_bin_rmse": {s: bins[i].tolist() for i, s in enumerate(SEASONS)},
        "paired_test_chips": 150, "feature_layer": "Fine-tuned annual teacher final encoder layer, spatially averaged and L2-normalized",
        "feature_distance_median": {s: float(np.median(v)) for s, v in distances.items()},
        "feature_distance_q10_q90": {s: np.quantile(v, [.1, .9]).tolist() for s, v in distances.items()},
        "winter_distance_greater_than_summer_count": int(np.sum(distances["winter"] > distances["summer"])),
        "winter_distance_greater_than_autumn_count": int(np.sum(distances["winter"] > distances["autumn"])),
        "source_features_sha256": hashlib.sha256(FEATURES.read_bytes()).hexdigest()}
    (OUTPUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__": main()
