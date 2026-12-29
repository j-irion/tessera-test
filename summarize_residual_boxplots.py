"""Export numeric summaries and LaTeX tables matching the spring residual boxplots."""
import csv
import json
from pathlib import Path

import numpy as np

from biomassters_teacher_residuals_common import LABELS, ROOT

TEACHER_DIR = ROOT / "data/runs/biomassters_teacher_residuals_02/spring"
STUDENT_DIR = ROOT / "data/runs/biomassters_student_residuals_01"
OUT = ROOT / "results/residual_boxplot_values_01"
MODELS = {
    "teacher": ("ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl"),
    "student": ("supervised", "ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl"),
}
NAMES = {
    "supervised": "Supervised", "ssl4eo": "SSL4EO", "dofa": "DOFA", "terramind": "TerraMind",
    "resnet50": "ResNet-50", "convnext_xl": "ConvNeXt-XL",
}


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
    return rows


def make_wide(rows):
    header = ["kind", "model", "training_budget", "metric", "Overall", "0-<100", "100-<200", "200-<300", "300+"]
    out = [header]
    for budget in ("full", "random10"):
        kind = rows[0]["kind"]
        for model in MODELS[kind]:
            group = [r for r in rows if r["model"] == model and r["training_budget"] == budget]
            group.sort(key=lambda r: LABELS.index(r["gt_bin_mg_ha"]))
            overall_mean = sum(r["pixels"] * r["exact_mean_residual"] for r in group) / sum(r["pixels"] for r in group)
            for metric, label in (("exact_mean_residual", "Exact mean (all pixels)"), ("sample_median", "Sample median"),
                                  ("sample_q25", "Sample 25th percentile"), ("sample_q75", "Sample 75th percentile"),
                                  ("sample_p05", "Sample 5th percentile"), ("sample_p95", "Sample 95th percentile")):
                vals = [r[metric] for r in group]
                vals = [overall_mean, *vals] if metric == "exact_mean_residual" else ["–", *vals]
                out.append([kind, model, budget, label, *[v if isinstance(v, str) else f"{v:.2f}" for v in vals]])
    return out


def figure_table_section(rows):
    """Four chosen alternative figures, each followed directly by its numeric table."""
    blocks = []
    for kind in ("teacher", "student"):
        for budget in ("full", "random10"):
            training = "Full spring training" if budget == "full" else r"Random 10\% spring training (653 chips)"
            training_short = "full spring training" if budget == "full" else r"random 10\% spring training"
            heading_training = "full" if budget == "full" else r"random 10\%"
            kind_title = "Teacher" if kind == "teacher" else "Student"
            suffix = "full" if budget == "full" else "10pct"
            models = MODELS[kind]
            label_name = "Supervised" if kind == "student" else "Teacher"
            fig_path = f"figures/{kind}_residual_panels_{suffix}.pdf"
            caption_fig = (f"Signed spring-{kind} residuals by GT biomass range, {training_short}. "
                           r"Boxes show the median and interquartile range and whiskers show the 5th--95th percentile range. "
                           r"Residual is prediction minus GT (Mg/ha).")
            lines = [
                r"\clearpage",
                rf"\subsection*{{{kind_title} residual distributions: {heading_training} spring training}}",
                r"\begin{figure}[H]", r"\centering", rf"\includegraphics[width=0.92\textwidth]{{{fig_path}}}",
                rf"\caption{{{caption_fig}}}", rf"\label{{fig:{kind}-residuals-{suffix}}}", r"\end{figure}", "",
                r"\begin{table}[H]", r"\centering",
                rf"\caption{{Numerical values for the {kind_title.lower()} panels above ({training}): signed residuals in Mg/ha by GT biomass range.}}",
                rf"\label{{tab:{kind}-residual-values-{suffix}}}",
                r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
                r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
                rf"{label_name} & $0$--$<100$ & $100$--$<200$ & $200$--$<300$ & $300+$ \\", r"\midrule",
                r"\multicolumn{5}{@{}l}{\textbf{Mean residual (exact, all test pixels)}} \\",
            ]
            # Build groups in the same order as figure panels.
            order = models
            groups = []
            for m in order:
                group = [r for r in rows if r["kind"] == kind and r["model"] == m and r["training_budget"] == budget]
                group.sort(key=lambda r: LABELS.index(r["gt_bin_mg_ha"]))
                if len(group) != 4: raise ValueError(f"Incomplete residual group: {kind}/{budget}/{m}")
                name = ("Supervised" if m == "supervised" else f"{NAMES[m]} KD") if kind == "student" else NAMES[m]
                groups.append((name, group))
            for name, group in groups:
                lines.append(f"{name} & " + " & ".join(f"{r['exact_mean_residual']:.1f}" for r in group) + r" \\")
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{5}{@{}l}{\textbf{Median [Q25, Q75] (box in figure)}} \\")
            for name, group in groups:
                lines.append(f"{name} & " + " & ".join(f"{r['sample_median']:.1f} [{r['sample_q25']:.1f},{r['sample_q75']:.1f}]" for r in group) + r" \\")
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{5}{@{}l}{\textbf{[5th, 95th] percentiles (whiskers in figure)}} \\")
            for name, group in groups:
                lines.append(f"{name} & " + " & ".join(f"[{r['sample_p05']:.1f},{r['sample_p95']:.1f}]" for r in group) + r" \\")
            foot = (r"Mean residuals use all test pixels in each GT bin (denominators 135,998,993, 35,832,086, 7,744,711 and 2,155,538). "
                    r"Quantiles use the same up-to-12,000-pixel uniform samples per bin as the figure above and are approximate. "
                    r"GT ranges are in Mg/ha; negative residuals indicate underestimation.")
            if kind == "student":
                foot += r" Each KD student uses its model's full-data spring teacher."
            lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
                      r"\parbox{\textwidth}{\footnotesize " + foot + "}", r"\end{table}"]
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def main():
    if OUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    all_rows = [r for kind in ("teacher", "student") for b in ("full", "random10") for m in MODELS[kind] for r in load_group(kind, b, m)]
    columns = list(all_rows[0].keys())
    with (OUT / "residual_boxplot_summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns); w.writeheader(); w.writerows(all_rows)
    for kind in ("teacher", "student"):
        wide = make_wide([r for r in all_rows if r["kind"] == kind])
        with (OUT / f"{kind}_residual_by_gt_bin_wide.csv").open("x", newline="") as f:
            csv.writer(f).writerows(wide)
    (OUT / "figure_table_sections.tex").write_text(figure_table_section(all_rows) + "\n")
    print(f"Saved residual boxplot tables to {OUT}", flush=True)


if __name__ == "__main__": main()
