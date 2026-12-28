"""Alternative spring-teacher residual boxplots, split by training budget."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_biomassters_teacher_residuals import BOX_COLORS, DISPLAY, INK, load

OUTPUT = Path(__file__).resolve().parent / "figures/teacher_residual_boxplot_alternatives_01"
BINS = ("0–<100", "100–<200", "200–<300", "300+")


def axis_limits(groups):
    """Use the same limits for the two budgets, including zero and all whiskers."""
    per_bin = []
    for i in range(4):
        samples = [entry[3][i][1] for group in groups for entry in group]
        quantiles = np.array([np.quantile(x, [.05, .95]) for x in samples])
        lo, hi = min(0., quantiles[:, 0].min()), max(0., quantiles[:, 1].max())
        pad = max(10., (hi - lo) * .06)
        per_bin.append((lo - pad, hi + pad))
    return (min(x[0] for x in per_bin), max(x[1] for x in per_bin)), per_bin


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8d0d8")
    ax.tick_params(colors=INK, length=0, pad=5)
    ax.set_axisbelow(True)


def boxes(ax, values, colors, horizontal=False):
    result = ax.boxplot(values, orientation="horizontal" if horizontal else "vertical", whis=(5, 95), showfliers=False, patch_artist=True,
                        boxprops={"edgecolor": INK, "alpha": .55},
                        medianprops={"color": INK, "linewidth": 1.8},
                        whiskerprops={"color": INK}, capprops={"color": INK})
    for box, color in zip(result["boxes"], colors): box.set_facecolor(color)


def finish(fig, stem, subtitle, note):
    fig.text(.01, .98, subtitle, fontsize=10, color="#587087", va="top")
    fig.text(.01, .012, "Residual = prediction − GT · boxes: 25th–75th percentiles and median · whiskers: 5th–95th percentiles; outliers omitted.\n"
             "Up to 12,000 pixels sampled uniformly per bin; sampled quantiles are approximate. " + note,
             fontsize=8, color="#587087", va="bottom")
    fig.tight_layout(rect=(.01, .15, .99, .93))
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{stem}.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    groups = load("spring")
    if len(groups) != 2 or any(len(group) != 5 for group in groups): raise ValueError("Expected five teachers per budget")
    common, per_bin = axis_limits(groups)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold", "text.color": INK,
                         "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    for group in groups:
        budget = group[0][0]
        if any(entry[0] != budget for entry in group): raise ValueError("Mixed training budgets")
        label = "Full spring training · 6,531 chips" if budget == "full" else "Random 10% spring training · 653 chips"
        subtitle = f"{label} · March test images · 2,773 held-out chips"

        fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.3), sharey=True)
        for ax, (_, model, _, samples) in zip(axes.flat, group):
            boxes(ax, [y for _, y in samples], BOX_COLORS)
            ax.set_title(DISPLAY[model], color=INK); ax.set_ylim(*common); ax.axhline(0, color=INK, lw=.9)
            ax.set_xticks(range(1, 5), BINS, rotation=20, ha="right"); ax.grid(axis="y", alpha=.2); style(ax)
        axes.flat[-1].set_visible(False)
        axes[0, 0].set_ylabel("Residual (Mg/ha)"); axes[1, 0].set_ylabel("Residual (Mg/ha)")
        fig.text(.5, .085, "GT biomass range (Mg/ha)", ha="center", color=INK)
        finish(fig, f"01_teacher_panels_{budget}", subtitle, "Same residual scale for both training budgets.")

        fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))
        for i, ax in enumerate(axes.flat):
            boxes(ax, [entry[3][i][1] for entry in group], [BOX_COLORS[i]] * len(group))
            ax.set_title(f"GT biomass {BINS[i]} Mg/ha", color=INK); ax.set_ylim(*per_bin[i]); ax.axhline(0, color=INK, lw=.9)
            ax.set_xticks(range(1, 6), [DISPLAY[entry[1]] for entry in group], rotation=15, ha="right", fontsize=9)
            ax.grid(axis="y", alpha=.2); style(ax)
        axes[0, 0].set_ylabel("Residual (Mg/ha)"); axes[1, 0].set_ylabel("Residual (Mg/ha)")
        fig.text(.5, .085, "Teacher model", ha="center", color=INK)
        finish(fig, f"02_biomass_panels_{budget}", subtitle,
               "Y-axis scales differ by bin but match across the two training budgets.")

        fig, axes = plt.subplots(5, 1, figsize=(10.5, 11.5), sharex=True)
        for ax, (_, model, _, samples) in zip(axes, group):
            boxes(ax, [y for _, y in samples], BOX_COLORS, horizontal=True)
            ax.set_title(DISPLAY[model], color=INK, loc="left"); ax.set_xlim(*common); ax.axvline(0, color=INK, lw=.9)
            ax.set_yticks(range(1, 5), BINS); ax.invert_yaxis(); ax.grid(axis="x", alpha=.2); style(ax)
        fig.text(.5, .085, "Residual (Mg/ha)", ha="center", color=INK)
        finish(fig, f"03_horizontal_panels_{budget}", subtitle,
               "Rows are GT biomass ranges (Mg/ha); same residual scale for both training budgets.")
    print(f"Saved alternative figures to {OUTPUT}", flush=True)


if __name__ == "__main__": main()
