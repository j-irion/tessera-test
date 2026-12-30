"""Compare four training chips with within-chip spatial shuffles."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_biomassters_spatial_clusters import process_null_chip


STEM = "four_spatial_shuffle"


def extract_rows(rows, index, permutations):
    """Summarize the observed layout and shuffle replicates for one chip."""
    selected = [row for row in rows if row["bin_id"] == "b0_100"]
    observed = [row for row in selected if row["layout"] == "observed"]
    shuffled = [row for row in selected if row["layout"] == "shuffled"]
    if len(observed) != 1 or len(shuffled) != permutations:
        raise ValueError("Expected one observed row and the requested shuffle rows")
    pixels = observed[0]["pixels"]
    if any(row["pixels"] != pixels or row["chip_id"] != observed[0]["chip_id"] for row in shuffled):
        raise ValueError("Shuffles must preserve chip ID and bin pixel count")

    result = []
    for layout, group in (("observed", observed), ("shuffle_mean", shuffled)):
        result.append({
            "chip_id": observed[0]["chip_id"], "chip_index": index, "layout": layout,
            "bin_id": "b0_100", "bin_pixels": pixels, "permutations": permutations,
            "seed_provenance": "numpy SeedSequence([234, chip_index, replicate]); replicate=0..permutations-1",
            "mean_local_sd9": np.mean([r["local_sd9_sum"] / pixels for r in group]) if pixels else float("nan"),
            "patch_ge100_percent": np.mean([100 * r["pixels_ge100"] / pixels for r in group]) if pixels else float("nan"),
        })
    return result


def plot_rows(rows, permutations):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained")
    observed = [r for r in rows if r["layout"] == "observed"]
    shuffled = [r for r in rows if r["layout"] == "shuffle_mean"]
    x = np.arange(len(observed))
    for ax, key, ylabel in zip(axes, ("mean_local_sd9", "patch_ge100_percent"),
                               ("Mean 9×9 local SD (Mg/ha)", "Bin pixels in patches ≥100 px (%)")):
        ax.bar(x - 0.19, [r[key] for r in observed], 0.38, label="Observed")
        ax.bar(x + 0.19, [r[key] for r in shuffled], 0.38, label=f"Mean of {permutations} shuffles")
        ax.set_xticks(x, [f'{r["chip_id"]}\n{r["bin_pixels"]:,} bin px' for r in observed], rotation=0)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(1, max(r[key] for r in rows)) * 1.12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2)
    fig.suptitle("Training chips: observed vs within-chip spatial shuffle", y=0.99)
    fig.text(0.5, 0.01, "0 ≤ biomass < 100 Mg/ha; SD conditional on center pixel in bin; edge windows use available pixels.\n"
             "Shuffles preserve equal bin pixels per chip; descriptive null, not a significance test; patches are 8-connected.",
             ha="center", va="bottom", fontsize=9)
    fig.set_layout_engine("constrained", rect=(0, 0.12, 1, 0.84))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=10)
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error("--permutations must be positive")
    if not args.output.is_dir():
        parser.error("--output must be an existing directory")
    paths = [args.output / f"{STEM}.{suffix}" for suffix in ("csv", "png", "pdf")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Output files already exist; choose an empty output location")
    metadata = args.project / "data/biomassters_dataset_structure_02/metadata.json"
    ids = json.loads(metadata.read_text())["example_chips"]
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError("metadata example_chips must contain four distinct chip IDs")
    folder = args.project / "data/biomassters_paper_01/train_agbm"
    rows = []
    for index, chip_id in enumerate(ids):
        rows.extend(extract_rows(process_null_chip((chip_id, folder, index, args.permutations)), index, args.permutations))
    with paths[0].open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig = plot_rows(rows, args.permutations)
    try:
        for path in paths[1:]:
            with path.open("xb") as handle:
                fig.savefig(handle, format=path.suffix[1:], dpi=200)
    finally:
        plt.close(fig)
    print("Saved " + ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
