"""Visualize BioMassters chip splits, monthly availability and March biomass."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
TRACKER = ROOT / "data/biomassters_archive_01/biomassters_chip_tracker.csv"
MANIFESTS = ROOT / "manifests/biomassters_year_seasons_01"
PERCENTILES = ROOT / "results/biomassters_percentile_counts_01/per_chip_percentiles.csv"
OUT = ROOT / "results/biomassters_setup_01"
FIGURES = [ROOT / "figures/biomassters_setup_monthly.pdf", ROOT / "figures/biomassters_setup_biomass.pdf"]
SPLITS = ("train", "val", "test")
MONTHS = ("Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug")
SEASONS = {"autumn": (0, 1, 2), "winter": (3, 4, 5), "spring": (6, 7, 8), "summer": (9, 10, 11)}
COLORS = ("#0072b2", "#e69f00", "#009e73")


def load_ids():
    paths = {"train": "train_Data_list.csv", "val": "teacher_val_Data_list.csv", "test": "test_Data_list.csv"}
    result = {}
    for split, name in paths.items():
        with (MANIFESTS / name).open(newline="") as f:
            ids = [row["chip_id"] for row in csv.DictReader(f)]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate IDs in {split}")
        result[split] = set(ids)
    if sum(map(len, result.values())) != len(set.union(*result.values())):
        raise ValueError("Split IDs overlap")
    return result


def monthly_counts(rows, ids):
    lookup = {chip: split for split, chips in ids.items() for chip in chips}
    counts = {s: [0] * 12 for s in ids}
    cloudy = {s: [0] * 12 for s in ids}
    observed = {s: set() for s in ids}
    for row in rows:
        split = lookup.get(row["chip_id"])
        if split is None or row["satellite"] != "S2":
            continue
        name = row["filename"]
        month = int(name[-6:-4])
        if not 0 <= month < 12 or name != f"{row['chip_id']}_S2_{month:02d}.tif":
            raise ValueError(f"Unexpected filename: {name}")
        pair = (row["chip_id"], month)
        if pair in observed[split]:
            raise ValueError(f"Duplicate observation: {name}")
        observed[split].add(pair)
        cloud = float(row["cloud_percentage"])
        if not 0 <= cloud <= 100:
            raise ValueError(f"Invalid cloud percentage: {name}")
        counts[split][month] += 1
        cloudy[split][month] += cloud >= 95
    return counts, cloudy, observed


def main():
    if OUT.exists() or any(p.exists() for p in FIGURES):
        raise FileExistsError("Refusing to overwrite the setup analysis or figures")
    ids = load_ids()
    with TRACKER.open(newline="") as f:
        counts, cloudy, observed = monthly_counts(csv.DictReader(f), ids)
    coverage = json.loads((MANIFESTS / "coverage.json").read_text())["splits"]
    for s in SPLITS:
        if sum(counts[s]) != coverage[s]["observations"]:
            raise ValueError(f"Observation count mismatch: {s}")
        for season, months in SEASONS.items():
            saved = coverage[s]["seasons"][season]
            chips = {chip for chip, m in observed[s] if m in months}
            if (len(chips), sum(counts[s][m] for m in months), sum(cloudy[s][m] for m in months)) != (
                saved["chips"], saved["observations"], saved["cloud_ge_95_percent"]
            ):
                raise ValueError(f"Season coverage mismatch: {s}/{season}")
    medians = {s: [] for s in SPLITS}
    march_ids = {s: set() for s in SPLITS}
    with PERCENTILES.open(newline="") as f:
        for row in csv.DictReader(f):
            s, chip = row["split"], row["chip_id"]
            if chip not in ids[s] or chip in march_ids[s] or (chip, 6) not in observed[s]:
                raise ValueError(f"Invalid March biomass entry: {s}/{chip}")
            march_ids[s].add(chip)
            medians[s].append(float(row["p50_mg_ha"]))
    for s in SPLITS:
        if len(march_ids[s]) != counts[s][6] or not np.isfinite(medians[s]).all():
            raise ValueError(f"March biomass count mismatch: {s}")
    summary = {"months": MONTHS, "notes": "Monthly observations include all cloud levels; p50 uses every reference pixel in each March chip.", "splits": {}}
    for s in SPLITS:
        summary["splits"][s] = {"chips": len(ids[s]), "monthly_images": counts[s],
            "monthly_cloud_ge_95": cloudy[s], "march_chips": len(medians[s]),
            "median_of_chip_medians": float(np.median(medians[s])),
            "chips_median_gt_90": sum(x > 90 for x in medians[s])}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    x = np.arange(12)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.3), sharex=True, constrained_layout=True)
    for s, color in zip(SPLITS, COLORS):
        label = f"{s.title()} (n={len(ids[s]):,} chips)"
        axes[0].plot(x, np.array(counts[s]) * 100 / len(ids[s]), "o-", label=label, color=color, lw=1.8, ms=4)
        axes[1].plot(x, np.array(cloudy[s]) * 100 / np.array(counts[s]), "o-", label=label, color=color, lw=1.8, ms=4)
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
        for boundary in (2.5, 5.5, 8.5):
            ax.axvline(boundary, color=".8", lw=.8, ls="--")
        ax.set_xlim(-.3, 11.3)
    axes[0].set_ylabel("Chips with image (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(ncol=3, fontsize=8, loc="lower right")
    axes[1].set_ylabel("Images $\\geq$95% cloudy (%)")
    axes[1].set_ylim(bottom=0)
    axes[1].set_xticks(x, MONTHS)
    axes[1].set_xlabel("Monthly image (Sep–Dec precede the biomass reference year)")
    fig.savefig(FIGURES[0]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 3.5), constrained_layout=True)
    for s, color in zip(SPLITS, COLORS):
        a = np.sort(medians[s])
        ax.step(a, np.arange(1, len(a) + 1) / len(a) * 100, where="post", color=color,
                label=f"{s.title()} (n={len(a):,})", lw=1.8)
    ax.set(xlabel="Median reference biomass per chip (Mg/ha)", ylabel="Chips at or below value (%)", xlim=(0, 175), ylim=(0, 101))
    ax.grid(alpha=.25); ax.legend(fontsize=9, loc="lower right")
    fig.savefig(FIGURES[1]); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
