"""Compare dropout uncertainty across one-month, spring and annual teachers."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from biomassters_teacher_residuals_common import LABELS, ROOT
from plot_biomassters_teacher_residuals import DISPLAY, INK

SOURCE = ROOT / "data/runs/biomassters_temporal_mc_dropout_01"
SPRING = ROOT / "results/biomassters_spring_mc_dropout_01"
OUTPUT = SOURCE / "summary"
MODELS = ("ssl4eo", "dofa", "terramind")


def load_results(matched_only=False):
    groups = {"full": [], "random10": []}
    for budget in groups:
        scopes = ("one_month", "spring", "annual_march") if budget == "full" else ("one_month", "spring")
        if budget == "full" and not matched_only: scopes += ("annual_year",)
        for scope in scopes:
            entries = []
            for model in MODELS:
                base = (SPRING / budget if scope == "spring" else SOURCE / scope / budget) / model
                item = json.loads(base.with_suffix(".json").read_text())
                observations = 30072 if scope == "annual_year" else 2773
                if (item["teacher"] != model or item["training_budget"] != budget or item["mc_passes"] != 30
                        or item["std_ddof"] != 1 or item["test_observations"] != observations):
                    raise ValueError(f"Unexpected MC-dropout metadata: {base}")
                if scope != "spring" and item["scope"] != scope: raise ValueError(f"Unexpected scope: {base}")
                if [x["bin"] for x in item["bins"]] != list(LABELS) or item["overall"]["pixels"] != observations * 256 * 256:
                    raise ValueError(f"Unexpected test pixels: {base}")
                if sum(x["pixels"] for x in item["bins"]) != item["overall"]["pixels"]: raise ValueError(f"Unexpected bin counts: {base}")
                entries.append(item)
            groups[budget].append((scope, entries))
    return groups


def main(matched_only=False):
    output = SOURCE / "summary_march" if matched_only else OUTPUT
    if output.exists(): raise FileExistsError(f"Refusing to overwrite {output}")
    groups = load_results(matched_only); output.mkdir(parents=True, exist_ok=False)
    with (output / "temporal_mc_dropout_summary.csv").open("x", newline="") as f:
        w=csv.writer(f); w.writerow(("training_period_test_scope", "training_budget", "teacher", "reference_biomass_bin", "pixels",
                                    "deterministic_rmse", "mc_mean_rmse", "mc_mean_mae", "mean_dropout_std", "std_abs_error_pearson_r"))
        for budget, regimes in groups.items():
            for scope, entries in regimes:
                for item in entries:
                    for label, stats in zip(("overall", *LABELS), (item["overall"], *item["bins"])):
                        w.writerow((scope, budget, item["teacher"], label, stats["pixels"], stats["deterministic_rmse"],
                                    stats["mc_mean_rmse"], stats["mc_mean_mae"], stats["mean_dropout_std"], stats["std_abs_error_pearson_r"]))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    names = {"one_month": "March-trained · March test", "spring": "Spring-trained · March test",
             "annual_march": "Annual-trained · March test", "annual_year": "Annual-trained · all-year test"}
    for budget, regimes in groups.items():
        for key, stem, cmap, vmin, vmax, bar in (
            ("mean_dropout_std", "mean_dropout_std", "Blues", 0., None, "Mean dropout SD (Mg/ha)"),
            ("std_abs_error_pearson_r", "std_error_correlation", "RdBu_r", -1., 1., "Pearson r"),
        ):
            matrices = [np.array([[np.nan if stats[key] is None else stats[key]
                         for stats in (entries[i]["overall"], *entries[i]["bins"])] for _, entries in regimes]) for i in range(len(MODELS))]
            if not any(np.isfinite(m).any() for m in matrices): raise ValueError(f"No finite values for {key}")
            upper=max(float(np.nanmax(m)) for m in matrices if np.isfinite(m).any()) if vmax is None else vmax
            if upper <= vmin: upper = vmin + 1.
            fig, axes=plt.subplots(1,3,figsize=(13.5, 5.2 if budget == "full" else 3.8),sharey=True,layout="constrained")
            fig.suptitle("Full training" if budget == "full" else "Random 10% training", fontsize=10, color="#587087")
            for ax, model, matrix in zip(axes, MODELS, matrices):
                im=ax.imshow(matrix,cmap=cmap,vmin=vmin,vmax=upper,aspect="auto")
                for i in range(matrix.shape[0]):
                    for j in range(matrix.shape[1]):
                        value=matrix[i,j]; text="–" if not np.isfinite(value) else f"{value:.2f}"
                        dark=np.isfinite(value) and (value > (vmin+upper)*.65 if key == "mean_dropout_std" else abs(value) > .6)
                        ax.text(j,i,text,ha="center",va="center",fontsize=9,color="white" if dark else INK)
                ax.set_title(DISPLAY[model],fontsize=11,color=INK)
                ax.set_xticks(range(5),("Overall","0–<100","100–<200","200–<300","300+"),rotation=30,ha="right",fontsize=8)
                ax.set_yticks(range(len(regimes)),[names[scope] for scope,_ in regimes],fontsize=8)
                ax.tick_params(length=0,colors=INK)
                for spine in ax.spines.values(): spine.set_visible(False)
            cb=fig.colorbar(im,ax=axes,pad=.02,shrink=.8); cb.set_label(bar)
            note = "All rows use the same March test chips." if matched_only or budget == "random10" else "Annual/all-year pools repeated chip-months."
            fig.text(.01,-.05,f"30 dropout passes · regression head only · GT biomass bins in Mg/ha. {note}\n"
                     "Head-only spread is uncalibrated; Pearson correlation with absolute error is descriptive and pixels are spatially dependent.",fontsize=8,color="#587087")
            for ext in ("png","pdf"): fig.savefig(output/f"{stem}_{budget}.{ext}",dpi=220,facecolor="white",bbox_inches="tight")
            plt.close(fig)
    print(f"Saved temporal MC-dropout comparisons to {output}",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--matched-only",action="store_true"); main(p.parse_args().matched_only)
