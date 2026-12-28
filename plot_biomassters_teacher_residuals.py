"""Plot sampled signed residuals and export full-pixel bias summaries."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from biomassters_teacher_residuals_common import LABELS, MODELS, OUTPUT

DISPLAY = {"ssl4eo": "SSL4EO", "dofa": "DOFA", "terramind": "TerraMind", "resnet50": "ResNet-50", "convnext_xl": "ConvNeXt-XL"}
COLORS = ("#3b6fb6", "#208a87", "#d08b37", "#ad5061")
BOX_COLORS = ("#0072b2", "#009e73", "#d55e00", "#a96a9b")
INK = "#19334d"


def load(scope):
    groups = (("full", MODELS), ("random10", MODELS)) if scope == "spring" else (("full", ("terramind", "ssl4eo", "dofa")),)
    results = []
    for budget, models in groups:
        row = []
        for model in models:
            base = OUTPUT / scope / budget / model
            if scope == "annual" and model == "dofa" and not base.with_suffix(".json").exists():
                print("Annual DOFA was not successfully evaluated; omitting it.", flush=True); continue
            info = json.loads(base.with_suffix(".json").read_text())
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
                samples = [(data[f"truth_{i}"].copy(), data[f"residual_{i}"].copy()) for i in range(4)]
            if info["scope"] != scope or info["teacher"] != model or info["training_budget"] != budget:
                raise ValueError(f"Residual metadata mismatch: {base}")
            if any(len(x) != entry["sample_size"] or len(x) != len(y) for (x, y), entry in zip(samples, info["bins"])):
                raise ValueError(f"Residual sample mismatch: {base}")
            row.append((budget, model, info, samples))
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("scope", choices=("spring", "annual")); args = parser.parse_args()
    root = OUTPUT / "figures"; root.mkdir(parents=True, exist_ok=True)
    paths = [root / f"{args.scope}_{kind}.{ext}" for kind in ("residual_scatter", "residual_boxplots") for ext in ("png", "pdf")]
    table = root / f"{args.scope}_bias_summary.csv"
    if table.exists() or any(p.exists() for p in paths): raise FileExistsError(f"Refusing to overwrite {args.scope} plots")
    groups = load(args.scope); all_entries = [entry for group in groups for entry in group]
    if not all_entries: raise ValueError("No residual evaluations")
    all_truth = np.concatenate([x for _, _, _, samples in all_entries for x, _ in samples])
    all_residual = np.concatenate([y for _, _, _, samples in all_entries for _, y in samples])
    xmax = max(100., float(np.quantile(all_truth, .995))); ymax = max(100., float(np.quantile(np.abs(all_residual), .995)))
    cols = max(map(len, groups)); rows = len(groups)
    fig, axes = plt.subplots(rows, cols, figsize=(3.55 * cols, 3.35 * rows), squeeze=False, sharex=True, sharey=True)
    for i, group in enumerate(groups):
        for j, (budget, model, _, samples) in enumerate(group):
            ax = axes[i, j]
            for k, (truth, residual) in enumerate(samples):
                ax.scatter(truth, residual, s=1.1, alpha=.12, c=COLORS[k], rasterized=True, linewidths=0)
            ax.axhline(0, color="black", linewidth=.8); ax.set_xlim(0, xmax); ax.set_ylim(-ymax, ymax)
            ax.set_title(f"{DISPLAY[model]} · {'full' if budget == 'full' else '10%'}", fontsize=10)
            ax.grid(alpha=.15); ax.set_xlabel("Reference biomass (Mg/ha)")
            if j == 0: ax.set_ylabel("Prediction − reference (Mg/ha)")
        for ax in axes[i, len(group):]: ax.set_visible(False)
    fig.suptitle("Signed teacher residuals · " + ("March test images" if args.scope == "spring" else "all available annual test images"), fontsize=13)
    fig.text(.5, .012, "Up to 12,000 pixels sampled uniformly per biomass bin; axes show 99.5% sample quantiles; points outside are clipped.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .95))
    for ext in ("png", "pdf"): fig.savefig(root / f"{args.scope}_residual_scatter.{ext}", dpi=180)
    plt.close(fig)
    whiskers = np.array([b["sample_residual_quantiles_05_25_50_75_95"] for _, _, info, _ in all_entries for b in info["bins"]])
    bound = max(100., float(np.abs(whiskers[:, [0, 4]]).max()) * 1.05)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold", "text.color": INK,
                         "axes.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(rows, cols, figsize=(3.55 * cols, 3.35 * rows), squeeze=False, sharey=True)
    for i, group in enumerate(groups):
        for j, (budget, model, _, samples) in enumerate(group):
            ax = axes[i, j]
            boxes = ax.boxplot([residual for _, residual in samples], whis=(5, 95), showfliers=False, patch_artist=True,
                               boxprops={"edgecolor": INK, "alpha": .55},
                               medianprops={"color": INK, "linewidth": 1.8},
                               whiskerprops={"color": INK}, capprops={"color": INK})
            for box, color in zip(boxes["boxes"], BOX_COLORS): box.set_facecolor(color)
            ax.set_xticks(range(1, 5), ("0–<100", "100–<200", "200–<300", "300+"), rotation=30, ha="right", fontsize=8)
            ax.axhline(0, color=INK, linewidth=.9); ax.set_ylim(-bound, bound); ax.grid(axis="y", alpha=.2)
            ax.set_title(f"{DISPLAY[model]} · {'full' if budget == 'full' else '10%'}", fontsize=10, color=INK)
            if j == 0: ax.set_ylabel("Residual (Mg/ha)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#c8d0d8")
            ax.tick_params(colors=INK, length=0, pad=6); ax.set_axisbelow(True)
        for ax in axes[i, len(group):]: ax.set_visible(False)
    context = "Spring-trained teachers · March test images · 2,773 held-out chips" if args.scope == "spring" else "Annual teachers · all available test images · 2,773 held-out chips"
    fig.text(.01, .98, context, fontsize=9, color="#587087", va="top")
    fig.text(.5, .085, "GT biomass range (Mg/ha)", ha="center", color=INK)
    fig.text(.01, .01, "Residual = prediction − GT · boxes: 25th–75th percentiles and median · whiskers: 5th–95th percentiles; outliers not shown.\n"
             "Up to 12,000 pixels sampled uniformly per bin; sampled quantiles are approximate.", fontsize=8, color="#587087", va="bottom")
    fig.tight_layout(rect=(0, .14, 1, .94))
    for ext in ("png", "pdf"): fig.savefig(root / f"{args.scope}_residual_boxplots.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    with table.open("x", newline="") as f:
        writer = csv.writer(f); writer.writerow(("scope", "teacher", "training_budget", "reference_bin_mg_ha", "pixels", "mean_residual_mg_ha", "over_percent", "under_percent", "equal_percent", "sample_median_mg_ha", "sample_size"))
        for budget, model, info, _ in all_entries:
            for entry in info["bins"]:
                n = entry["count"]
                writer.writerow((args.scope, model, budget, entry["bin"], n, entry["mean_residual"], 100*entry["over_count"]/n, 100*entry["under_count"]/n, 100*entry["equal_count"]/n, entry["sample_residual_quantiles_05_25_50_75_95"][2], entry["sample_size"]))
    print(f"Saved figures and {table}", flush=True)


if __name__ == "__main__": main()
