"""Plot spring-student residuals using the teacher comparison styles."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_biomassters_residual_alternatives as teacher_plots
from biomassters_teacher_residuals_common import ROOT

SOURCE = ROOT / "data/runs/biomassters_student_residuals_01"
OUTPUT = ROOT / "figures/biomassters_student_residuals_01"
MODELS = ("supervised", "ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl")
DISPLAY = {"supervised": "Supervised", "ssl4eo": "SSL4EO KD", "dofa": "DOFA KD", "terramind": "TerraMind KD",
           "resnet50": "ResNet-50 KD", "convnext_xl": "ConvNeXt-XL KD"}


def load():
    groups = []
    for budget in ("full", "random10"):
        group = []
        for model in MODELS:
            base = SOURCE / budget / model
            info = json.loads(base.with_suffix(".json").read_text())
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
                samples = [(data[f"truth_{i}"].copy(), data[f"residual_{i}"].copy()) for i in range(4)]
            if info["scope"] != "spring" or info["student"] != model or info["training_budget"] != budget:
                raise ValueError(f"Student metadata mismatch: {base}")
            if len(info["bins"]) != 4 or any(len(x) != entry["sample_size"] or len(x) != len(y)
                                                  or not np.isfinite(x).all() or not np.isfinite(y).all()
                                                  for (x, y), entry in zip(samples, info["bins"])):
                raise ValueError(f"Student residual sample mismatch: {base}")
            group.append((budget, model, info, samples))
        groups.append(group)
    return groups


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not (SOURCE / "student_bias_summary.csv").is_file(): raise ValueError("Student evaluation is incomplete")
    groups = load(); common, per_bin = teacher_plots.axis_limits(groups)
    OUTPUT.mkdir(parents=True, exist_ok=False); teacher_plots.OUTPUT = OUTPUT
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                         "text.color": teacher_plots.INK, "axes.labelcolor": teacher_plots.INK,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    for group in groups:
        budget = group[0][0]
        label = "Full spring training · 6,531 chips" if budget == "full" else "Random 10% spring training · 653 chips"
        subtitle = f"{label} · students · March test images · 2,773 held-out chips"
        fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.3), sharey=True)
        for ax, (_, model, _, samples) in zip(axes.flat, group):
            teacher_plots.boxes(ax, [y for _, y in samples], teacher_plots.BOX_COLORS)
            ax.set_title(DISPLAY[model], color=teacher_plots.INK); ax.set_ylim(*common); ax.axhline(0, color=teacher_plots.INK, lw=.9)
            ax.set_xticks(range(1, 5), teacher_plots.BINS, rotation=20, ha="right"); ax.grid(axis="y", alpha=.2); teacher_plots.style(ax)
        axes[0, 0].set_ylabel("Residual (Mg/ha)"); axes[1, 0].set_ylabel("Residual (Mg/ha)")
        fig.text(.5, .085, "GT biomass range (Mg/ha)", ha="center", color=teacher_plots.INK)
        teacher_plots.finish(fig, f"01_student_panels_{budget}", subtitle, "Same residual scale for both training budgets.")

        fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))
        for i, ax in enumerate(axes.flat):
            teacher_plots.boxes(ax, [entry[3][i][1] for entry in group], [teacher_plots.BOX_COLORS[i]] * len(group))
            ax.set_title(f"GT biomass {teacher_plots.BINS[i]} Mg/ha", color=teacher_plots.INK)
            ax.set_ylim(*per_bin[i]); ax.axhline(0, color=teacher_plots.INK, lw=.9)
            ax.set_xticks(range(1, 7), [DISPLAY[entry[1]] for entry in group], rotation=20, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=.2); teacher_plots.style(ax)
        axes[0, 0].set_ylabel("Residual (Mg/ha)"); axes[1, 0].set_ylabel("Residual (Mg/ha)")
        fig.text(.5, .085, "Student model", ha="center", color=teacher_plots.INK)
        teacher_plots.finish(fig, f"02_biomass_panels_{budget}", subtitle,
                             "Y-axis scales differ by bin but match across the two training budgets.")
    print(f"Saved student figures to {OUTPUT}", flush=True)


if __name__ == "__main__": main()
