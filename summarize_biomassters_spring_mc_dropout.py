"""Summarize completed spring MC-dropout evaluations and plot descriptive diagnostics."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from biomassters_teacher_residuals_common import LABELS, MODELS, ROOT
from plot_biomassters_teacher_residuals import DISPLAY, INK

SOURCE = ROOT / "data/runs/biomassters_spring_mc_dropout_01"
OUTPUT = SOURCE / "summary"
COLUMNS = ("overall", *LABELS)


def load_results():
    groups = []
    for budget in ("full", "random10"):
        group = []
        for model in MODELS:
            base = SOURCE / budget / model
            info = json.loads(base.with_suffix(".json").read_text())
            if (info["teacher"] != model or info["training_budget"] != budget or info["mc_passes"] != 30
                    or info["test_observations"] != 2773 or info["std_ddof"] != 1):
                raise ValueError(f"Unexpected MC-dropout metadata: {base}")
            if [x["bin"] for x in info["bins"]] != list(LABELS) or sum(x["pixels"] for x in info["bins"]) != info["overall"]["pixels"]:
                raise ValueError(f"Unexpected biomass bins: {base}")
            if not base.with_suffix(".npz").is_file(): raise FileNotFoundError(base.with_suffix(".npz"))
            group.append(info)
        groups.append(group)
    return groups


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    groups = load_results()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    with (OUTPUT / "mc_dropout_summary.csv").open("x", newline="") as f:
        writer = csv.writer(f); writer.writerow(("teacher", "training_budget", "reference_biomass_bin", "pixels", "deterministic_rmse", "mc_mean_rmse", "mc_mean_mae", "mean_dropout_std", "std_abs_error_pearson_r"))
        for group in groups:
            for model in group:
                for label, item in zip(COLUMNS, (model["overall"], *model["bins"])):
                    writer.writerow((model["teacher"], model["training_budget"], label, item["pixels"], item["deterministic_rmse"],
                                     item["mc_mean_rmse"], item["mc_mean_mae"], item["mean_dropout_std"], item["std_abs_error_pearson_r"]))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    for key, stem, cmap, vmin, vmax, label in (
        ("mean_dropout_std", "01_mean_dropout_std", "Blues", 0., None, "Mean dropout SD (Mg/ha)"),
        ("std_abs_error_pearson_r", "02_std_error_correlation", "RdBu_r", -1., 1., "Pearson r"),
    ):
        matrices = [np.array([[np.nan if x[key] is None else x[key] for x in (item["overall"], *item["bins"])] for item in group]) for group in groups]
        if not any(np.isfinite(m).any() for m in matrices): raise ValueError(f"No finite values for {key}")
        upper = max(float(np.nanmax(m)) for m in matrices if np.isfinite(m).any()) if vmax is None else vmax
        if upper <= vmin: upper = vmin + 1.
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), sharey=True, layout="constrained")
        for ax, matrix, title in zip(axes, matrices, ("Full spring training", "Random 10% spring training")):
            im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=upper, aspect="auto")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    value = matrix[i,j]; text = "–" if not np.isfinite(value) else f"{value:.2f}"
                    dark = np.isfinite(value) and (value > (vmin+upper)*.65 if key == "mean_dropout_std" else abs(value) > .6)
                    ax.text(j, i, text, ha="center", va="center", fontsize=9, color="white" if dark else INK)
            ax.set_title(title, fontsize=11, color=INK); ax.set_xticks(range(5), ("Overall", "0–<100", "100–<200", "200–<300", "300+"), rotation=30, ha="right", fontsize=8)
            ax.set_yticks(range(5), [DISPLAY[m] for m in MODELS]); ax.tick_params(length=0, colors=INK)
            for spine in ax.spines.values(): spine.set_visible(False)
        cb=fig.colorbar(im, ax=axes, pad=.025, shrink=.8); cb.set_label(label)
        fig.text(.01, -.04, "30 dropout passes · regression head only · March test pixels from 2,773 chips · GT biomass bins in Mg/ha.\n"
                 "Uncertainty is uncalibrated; correlation with absolute error is descriptive and pixels are spatially dependent.", fontsize=8, color="#587087")
        for ext in ("png", "pdf"): fig.savefig(OUTPUT / f"{stem}.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    print(f"Saved MC-dropout summary and figures to {OUTPUT}", flush=True)


if __name__ == "__main__": main()
