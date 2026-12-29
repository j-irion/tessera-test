"""Plot per-epoch teacher and student learning curves at full and random-10% budgets."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/learning_curves_01/learning_curves.json"
OUT = ROOT / "figures/learning_curves_01"
INK = "#19334d"

TEACHER_STYLE = {
    "ssl4eo": ("#0072b2", "o", "SSL4EO"),
    "dofa": ("#009e73", "s", "DOFA"),
    "terramind": ("#d55e00", "^", "TerraMind"),
    "resnet50": ("#a96a9b", "D", "ResNet-50"),
    "convnext_xl": ("#19334d", "v", "ConvNeXt-XL"),
}
STUDENT_STYLE = {
    "supervised": ("#19334d", "o", "Supervised"),
    "ssl4eo": ("#0072b2", "s", "SSL4EO KD"),
    "dofa": ("#009e73", "^", "DOFA KD"),
    "terramind": ("#d55e00", "D", "TerraMind KD"),
    "resnet50": ("#a96a9b", "v", "ResNet-50 KD"),
    "convnext_xl": ("#e69f00", "P", "ConvNeXt-XL KD"),
}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c8d0d8")
    ax.tick_params(colors=INK, length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    for x in (30, 45):
        ax.axvline(x, color="#c8d0d8", lw=.8, ls="--", zorder=0)


def plot_group(runs, kind, period):
    models = [m for m in (TEACHER_STYLE if kind == "teacher" else STUDENT_STYLE)
              if any(r["model"] == m and r["training_period"] == period for r in runs)]
    styles = TEACHER_STYLE if kind == "teacher" else STUDENT_STYLE
    period_label = "One-month (March) training" if period == "one_month" else "Spring (March–May) training"
    kind_label = "Teachers" if kind == "teacher" else "Students (supervised and teacher-only KD)"
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), sharex=True, sharey=False)
    legend_handles = []
    for col, (budget, col_title) in enumerate((("full", "Full training (6,531 chips)"), ("random10", "Random 10% training (653 chips)"))):
        for row, metric, ylabel in ((0, "val_rmse", "Validation RMSE vs GT (Mg/ha)"), (1, "train_rmse", "Training RMSE (Mg/ha)")):
            ax = axes[row, col]
            for m in models:
                run = next(r for r in runs if r["kind"] == kind and r["training_period"] == period and r["model"] == m and r["training_budget"] == budget)
                pts = [p for p in run["points"] if p[metric] is not None]
                xs = [p["epoch"] for p in pts]; ys = [p[metric] for p in pts]
                color, marker, label = styles[m]
                lw = 2.3 if (kind == "student" and m == "supervised") else 1.8
                step = 2 if period == "one_month" else 4
                line, = ax.plot(xs, ys, color=color, lw=lw, marker=marker, ms=3.4, markevery=step, alpha=.94, label=label)
                if col == 0 and row == 0:
                    lr_tag = f" (lr {run['initial_lr']:.0e})".replace("e-0", "e-").replace("e+0", "e") if kind == "teacher" else ""
                    legend_handles.append((line, label + lr_tag))
                if row == 0:
                    ax.scatter([run["best_curve_epoch"]], [run["best_val_rmse"]], marker="*", s=62, color=color, edgecolors="white", linewidths=.6, zorder=6)
            ax.set_title(col_title if row == 0 else "", fontsize=11, fontweight="bold", color=INK)
            ax.margins(y=0.08)
            if row == 1:
                ax.set_xlabel("Completed training epochs", color=INK)
            if col == 0:
                ax.set_ylabel(ylabel, color=INK)
            ax.set_xlim(0, 51)
            style(ax)
    handles, labels = zip(*legend_handles)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .085), ncol=min(3, len(models)), frameon=False, fontsize=8.5)
    fig.text(.01, .985, f"{kind_label} learning curves · {period_label}", fontsize=12.5, fontweight="bold", color=INK, va="top")
    x_note = "x-axis = completed training epochs (epoch 0 = before training)" if kind == "teacher" else "x-axis = completed training epochs"
    fig.text(.01, .955, f"Validation evaluated against ground-truth reference maps · seed 234 · {x_note}",
             fontsize=8.8, color="#587087", va="top")
    if kind == "teacher":
        note = ("Stars mark the best-validation checkpoint; curves stop at early stopping (patience 10). Dashed vertical lines mark LR decays (epochs 30 and 45). Panels autoscale independently.\n"
                "Teacher training RMSE = sqrt(logged mean training MSE over the last L batches at the final logged batch of each epoch; window ends within 4 batches of epoch end).\n"
                "Validation RMSE is exact from the trainer log (rounded to 0.001 in logs) and always evaluated against GT.")
    else:
        note = ("Stars mark the best-validation checkpoint; all students run 50 epochs. Dashed vertical lines mark LR decays (epochs 30 and 45). Panels autoscale independently.\n"
                "Student training RMSE = sqrt(exact epoch mean training MSE from history.json). Validation RMSE is exact and always evaluated against GT.\n"
                "Training targets differ by method: the supervised student trains on GT biomass, whereas each KD student trains on its teacher's predictions.")
    fig.text(.01, .012, note, fontsize=7.4, color="#587087", va="bottom")
    fig.tight_layout(rect=(0, .14, 1, .935))
    stem = f"{kind}_{period}_learning_curves"
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    runs = json.loads(DATA.read_text())["runs"]
    if not runs:
        raise ValueError("No learning curves found")
    OUT.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    for kind in ("teacher", "student"):
        for period in ("spring", "one_month"):
            if any(r["kind"] == kind and r["training_period"] == period for r in runs):
                plot_group(runs, kind, period)
    print(f"Saved learning curve figures to {OUT}", flush=True)


if __name__ == "__main__": main()
