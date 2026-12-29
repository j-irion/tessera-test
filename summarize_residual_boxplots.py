"""Export numeric boxplot summaries matching the spring teacher and student figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from biomassters_teacher_residuals_common import LABELS, ROOT

TEACHER_DIR = ROOT / "data/runs/biomassters_teacher_residuals_02/spring"
STUDENT_DIR = ROOT / "data/runs/biomassters_student_residuals_01"
OUT = ROOT / "results/residual_boxplot_values_01"
MODELS = {
    "teacher": ("ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl"),
    "student": ("supervised", "ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl"),
}
DISPLAY = {
    "ssl4eo": "SSL4EO", "dofa": "DOFA", "terramind": "TerraMind",
    "resnet50": "ResNet-50", "convnext_xl": "ConvNeXt-XL", "supervised": "Supervised",
}
INK = "#19334d"


def load_group(kind, budget, model):
    base = (TEACHER_DIR if kind == "teacher" else STUDENT_DIR) / budget / model
    info = json.loads(base.with_suffix(".json").read_text())
    expected_key = "teacher" if kind == "teacher" else "student"
    if (info["scope"] != "spring" or info[expected_key] != model or info["training_budget"] != budget
            or info["test_chips"] != 2773 or [x["bin"] for x in info["bins"]] != list(LABELS)):
        raise ValueError(f"Unexpected residual metadata: {base}")
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
        quantiles = [np.quantile(data[f"residual_{i}"], [.05, .25, .5, .75, .95]) for i in range(4)]
        sample_lengths = [len(data[f"residual_{i}"]) for i in range(4)]
    rows = []
    for i, entry in enumerate(info["bins"]):
        n = entry["count"]
        saved_q = np.asarray(entry["sample_residual_quantiles_05_25_50_75_95"], dtype=float)
        if sample_lengths[i] != entry["sample_size"] or not np.allclose(quantiles[i], saved_q, rtol=0, atol=1e-4):
            raise ValueError(f"Saved quantiles do not match plotted samples: {base}, bin {i}")
        if n != entry["over_count"] + entry["under_count"] + entry["equal_count"] or not np.isfinite(entry["mean_residual"]):
            raise ValueError(f"Invalid full-pixel counts: {base}")
        q05, q25, q50, q75, q95 = (float(x) for x in quantiles[i])
        rows.append({
            "kind": kind, "model": model, "training_budget": budget, "gt_bin_mg_ha": LABELS[i],
            "pixels": n, "sample_size": entry["sample_size"],
            "exact_mean_residual": float(entry["mean_residual"]),
            "sample_p05": q05, "sample_q25": q25, "sample_median": q50, "sample_q75": q75, "sample_p95": q95,
            "sample_iqr": q75 - q25,
            "under_percent": 100 * entry["under_count"] / n, "over_percent": 100 * entry["over_count"] / n,
            "equal_percent": 100 * entry["equal_count"] / n,
            "overall_rmse": float(info["overall_rmse"]),
        })
    mean_all = sum(r["pixels"] * r["exact_mean_residual"] for r in rows) / sum(r["pixels"] for r in rows)
    return rows, mean_all


def make_wide(rows, budgets):
    header = ["model", "training_budget", "metric", "Overall", "0-<100", "100-<200", "200-<300", "300+"]
    out = [header]
    for budget in budgets:
        for model in dict.fromkeys(r["model"] for r in rows):
            group = [r for r in rows if r["model"] == model and r["training_budget"] == budget]
            group.sort(key=lambda r: LABELS.index(r["gt_bin_mg_ha"]))
            overall_mean = sum(r["pixels"] * r["exact_mean_residual"] for r in group) / sum(r["pixels"] for r in group)
            for metric, label in (("exact_mean_residual", "Exact mean (all pixels)"), ("sample_median", "Sample median"),
                                  ("sample_q25", "Sample 25th percentile"), ("sample_q75", "Sample 75th percentile"),
                                  ("sample_p05", "Sample 5th percentile"), ("sample_p95", "Sample 95th percentile")):
                vals = [r[metric] for r in group]
                vals = [overall_mean, *vals] if metric == "exact_mean_residual" else ["–", *vals]
                out.append([model, budget, label, *[v if isinstance(v, str) else f"{v:.2f}" for v in vals]])
    return out


def fmt_table(ax, title, col_labels, cells, bbox, fontsize=9, col_widths=None):
    ax.text(bbox[0], bbox[1] + bbox[3] + .028, title, transform=ax.transAxes, fontsize=10.5, fontweight="bold", color=INK)
    table = ax.table(cellText=cells, colLabels=col_labels, cellLoc="center", bbox=bbox, colWidths=col_widths)
    table.auto_set_font_size(False); table.set_fontsize(fontsize)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d5dde5"); cell.set_linewidth(.6)
        if r == 0:
            cell.set_facecolor("#e8eef4"); cell.set_text_props(weight="bold", color=INK)
        else:
            cell.set_facecolor("#f7f9fb" if r % 2 == 0 else "white"); cell.set_text_props(color=INK)
    return table


def main():
    if OUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    data = {kind: {(b, m): load_group(kind, b, m) for b in ("full", "random10") for m in MODELS[kind]}
            for kind in ("teacher", "student")}
    long_rows = [row for kind in ("teacher", "student") for group in data[kind].values() for row in group[0]]
    columns = list(long_rows[0].keys())
    with (OUT / "residual_boxplot_summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns); w.writeheader(); w.writerows(long_rows)
    for kind in ("teacher", "student"):
        wide = make_wide([r for group in data[kind].values() for r in group[0]], ("full", "random10"))
        with (OUT / f"{kind}_residual_by_gt_bin_wide.csv").open("x", newline="") as f:
            csv.writer(f).writerows(wide)

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    col_labels = ["Model", "0–<100", "100–<200", "200–<300", "300+"]
    widths = [.21, .20, .20, .20, .19]
    with PdfPages(OUT / "residual_vs_gt_biomass_tables.pdf") as pdf:
      for kind, kind_label in (("teacher", "Teachers"), ("student", "Students (supervised and KD)")):
        for budget, budget_label in (("full", "Full spring training"), ("random10", "Random 10% spring training")):
            fig, ax = plt.subplots(figsize=(11.69, 8.27), layout="constrained"); ax.axis("off")
            ax.text(0, .99, f"{kind_label} — residual vs GT biomass range", transform=ax.transAxes, fontsize=15, fontweight="bold", color=INK, va="top")
            ax.text(0, .955, f"{budget_label} · March test images from 2,773 held-out chips · residual = prediction − GT (Mg/ha)",
                    transform=ax.transAxes, fontsize=10, color="#587087", va="top")
            items = [(DISPLAY[m], m) for m in MODELS[kind]]
            labels = [name for name, _ in items]
            mean_rows, box_rows, whisker_rows = [], [], []
            for name, m in items:
                entries = data[kind][(budget, m)][0]
                overall_mean = sum(r["pixels"] * r["exact_mean_residual"] for r in entries) / sum(r["pixels"] for r in entries)
                mean_rows.append([name, f"{overall_mean:+.1f}", *[f"{r['exact_mean_residual']:+.1f}" for r in entries]])
                box_rows.append([name, *[f"{r['sample_median']:+.1f}  [{r['sample_q25']:+.1f}, {r['sample_q75']:+.1f}]" for r in entries]])
                whisker_rows.append([name, *[f"[{r['sample_p05']:+.1f}, {r['sample_p95']:+.1f}]" for r in entries]])
            mean_cols = ["Model", "Overall"] + col_labels[1:]
            fmt_table(ax, "1. Exact mean residual across all test pixels in each GT range", mean_cols, mean_rows, (.0, .62, 1., .22), fontsize=9,
                      col_widths=[.21, .12, .17, .17, .17, .16])
            fmt_table(ax, "2. Sample median and interquartile range (the box in the figures): median [25th, 75th]", col_labels, box_rows,
                      (.0, .33, 1., .22), fontsize=8.5, col_widths=widths)
            fmt_table(ax, "3. Sample whisker range: [5th, 95th percentiles]", col_labels, whisker_rows,
                      (.0, .105, 1., .15), fontsize=8.5, col_widths=widths)
            note = ("Negative = underestimation, positive = overestimation. GT ranges are in Mg/ha. Overall mean is weighted by exact bin pixel counts.\n"
                    "Quantiles (tables 2–3) come from up to 12,000 uniformly sampled pixels per GT bin and are approximate; table 1 uses all test pixels.")
            if kind == "student":
                note += "\n10% refers to the student's training budget; each KD student was trained on predictions from its model's full-data spring teacher."
            fig.text(.01, .025, note, fontsize=8.5, color="#587087")
            stem = f"{kind}_{budget}_residual_values"
            for ext in ("png", "pdf"):
                fig.savefig(OUT / f"{stem}.{ext}", dpi=200, facecolor="white", bbox_inches="tight")
            pdf.savefig(fig, facecolor="white", bbox_inches="tight")
            plt.close(fig)
    print(f"Saved residual boxplot values to {OUT}", flush=True)


if __name__ == "__main__": main()
