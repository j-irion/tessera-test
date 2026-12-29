"""Extract per-epoch training and validation curves from saved teacher/student runs (CPU only)."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "data/runs"

TEACHER_BUDGET_DIR = {
    ("one_month", "full"): RUNS / "biomassters_singlemonth_regularized_01",
    ("one_month", "random10"): RUNS / "biomassters_random10_teachers_01",
    ("spring", "full"): RUNS / "biomassters_3month_01/teachers/full",
    ("spring", "random10"): RUNS / "biomassters_3month_01/teachers/random10",
}
CNN_TEACHER_DIR = RUNS / "biomassters_spring_cnn_01/teachers"
STUDENT_DIR = {
    ("one_month", "ssl4eo"): RUNS / "biomassters_kd_random_seed234_01/students",
    ("one_month", "dofa"): RUNS / "biomassters_kd_random_seed234_01/students",
    ("one_month", "terramind"): RUNS / "biomassters_kd_random_seed234_01/students",
    ("one_month", "supervised"): RUNS / "biomassters_kd_random_seed234_01/students",
    ("spring", "supervised"): RUNS / "biomassters_3month_01/students/students",
    ("spring", "ssl4eo"): RUNS / "biomassters_3month_01/students/students",
    ("spring", "dofa"): RUNS / "biomassters_3month_01/students/students",
    ("spring", "terramind"): RUNS / "biomassters_3month_01/students/students",
    ("spring", "resnet50"): RUNS / "biomassters_spring_cnn_01/students/students",
    ("spring", "convnext_xl"): RUNS / "biomassters_spring_cnn_01/students/students",
}

LOSS_RE = re.compile(r"Epoch\s+\[(\d+)-(\d+)/(\d+)\].*?\bLoss\s+([0-9.]+)\s+\(([0-9.]+)\)\s+lr\s+([0-9.e+-]+)")
RMSE_RE = re.compile(r"\bRMSE\s+([0-9.]+)")


def parse_teacher_log(text):
    """Return per-epoch (validation RMSE, rolling-epoch mean train MSE, logged LR) keyed by completed epochs."""
    completed = 0
    vals = {}
    train_end = {}
    in_val = False
    lengths = set()
    max_boundary_offset = 0
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("INFO") and "Starting epoch" in line:
            completed += 1
            in_val = False
            continue
        if "[val]" in line and "MSE and RMSE" in line:
            in_val = True
            continue
        if in_val:
            m = RMSE_RE.search(line)
            if m:
                vals[completed] = float(m.group(1))
                in_val = False
                continue
        m = LOSS_RE.search(line)
        if m:
            e, b, length = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if e != completed - 1:
                raise ValueError(f"Training log epoch {e} does not follow completed={completed}")
            lengths.add(length)
            train_end[completed] = (float(m.group(5)), float(m.group(6)), b, length)
    if not vals or min(vals) != 0 or sorted(vals) != list(range(max(vals) + 1)):
        raise ValueError(f"Non-contiguous validation curve: {sorted(vals)[:3]}..{sorted(vals)[-3:]}")
    if len(lengths) != 1:
        raise ValueError(f"Multiple dataloader lengths seen: {lengths}")
    L = next(iter(lengths))
    if not train_end or sorted(train_end) != list(range(1, max(vals) + 1)):
        raise ValueError(f"Training epochs {sorted(train_end)} do not match validation epochs 1..{max(vals)}")
    train_mse = {}; lrs = {}
    for k, (avg_mse, lr, b, length) in train_end.items():
        offset = length - b
        if not 0 <= offset <= 4 or avg_mse <= 0 or lr <= 0:
            raise ValueError(f"Invalid end-of-epoch log record at epoch {k}: offset={offset}, mse={avg_mse}")
        max_boundary_offset = max(max_boundary_offset, offset)
        train_mse[k] = avg_mse; lrs[k] = lr
    return {"val_rmse": vals, "train_mse": train_mse, "lr": lrs, "dataloader_batches": L,
            "max_epoch_boundary_offset_batches": max_boundary_offset}


def parse_student_history(history, metrics):
    if [r["epoch"] for r in history] != list(range(1, len(history) + 1)) or len(history) != 50:
        raise ValueError("Student history must contain epochs 1..50")
    bi = min(range(len(history)), key=lambda i: history[i]["val_mse"])
    if history[bi]["epoch"] != metrics["best_epoch"] or abs(history[bi]["val_mse"] - metrics["best_val_mse"]) > 1e-6:
        raise ValueError("Student history best validation MSE/epoch disagrees with metrics.json")
    vals = {r["epoch"]: float(r["val_rmse"]) for r in history}
    tms = {r["epoch"]: float(r["train_mse"]) for r in history}
    lrs = {r["epoch"]: float(r["lr"]) for r in history}
    return {"val_rmse": vals, "train_mse": tms, "lr": lrs, "best_epoch": int(metrics["best_epoch"])}


def extract_all(output_dir, verify_checkpoints=True):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True)
    runs = []

    def add_teacher(period, model, budget, root, chips):
        logs = list(root.rglob("train.log-0"))
        if len(logs) != 1:
            raise ValueError(f"Expected one train.log-0 in {root}, got {logs}")
        parsed = parse_teacher_log(logs[0].read_text(errors="replace"))
        best_x = min(parsed["val_rmse"], key=lambda k: parsed["val_rmse"][k])
        ckpt_epoch = None
        if verify_checkpoints:
            import torch
            cks = list(root.rglob("checkpoint__best.pth"))
            if len(cks) != 1:
                raise ValueError(f"Expected one best checkpoint in {root}")
            state = torch.load(cks[0], map_location="cpu", mmap=True, weights_only=False)
            ckpt_epoch = int(state["epoch"])
            if ckpt_epoch != best_x:
                raise ValueError(f"Best checkpoint epoch {ckpt_epoch} differs from best validation curve epoch {best_x}")
            del state
        records = []
        for k in sorted(parsed["val_rmse"]):
            tm = parsed["train_mse"].get(k)
            records.append({
                "epoch": k, "val_rmse": parsed["val_rmse"][k],
                "train_loss_mse": tm, "train_rmse": math.sqrt(tm) if tm is not None else None,
                "lr_logged": parsed["lr"].get(k),
            })
        initial_lr = 1e-4 if model == "terramind" else 1e-5
        if abs(parsed["lr"][1] - initial_lr) > initial_lr * 1e-4:
            raise ValueError(f"Unexpected initial teacher LR for {model}/{budget}: {parsed['lr'][1]} vs {initial_lr}")
        runs.append({
            "training_period": period, "kind": "teacher", "model": model, "method_label": model, "initial_lr": initial_lr,
            "training_budget": budget, "training_chips": chips, "train_target": "reference",
            "train_rmse_source": "trainer rolling-window mean MSE over last L batches at last logged step (window offset <=4 batches from epoch end)",
            "log_file": str(logs[0]), "checkpoint_epoch": ckpt_epoch, "best_curve_epoch": best_x,
            "best_val_rmse": min(parsed["val_rmse"].values()), "max_epoch_boundary_offset_batches": parsed["max_epoch_boundary_offset_batches"],
            "points": records,
        })

    for period in ("one_month", "spring"):
        for budget in ("full", "random10"):
            chips = 6531 if budget == "full" else 653
            for m in ("ssl4eo", "dofa", "terramind"):
                root = TEACHER_BUDGET_DIR[(period, budget)] / m
                add_teacher(period, m, budget, root, chips)
            if period == "spring":
                for m in ("resnet50", "convnext_xl"):
                    root = CNN_TEACHER_DIR / budget / m
                    add_teacher(period, m, budget, root, chips)

    for period in ("one_month", "spring"):
        models = ("supervised", "ssl4eo", "dofa", "terramind") if period == "one_month" else ("supervised", "ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl")
        for budget in ("full", "random10"):
            chips = 6531 if budget == "full" else 653
            for m in models:
                folder = STUDENT_DIR[(period, m)] / f"{m}_{budget}"
                history = json.loads((folder / "history.json").read_text())
                metrics = json.loads((folder / "metrics.json").read_text())
                if metrics["seed"] != 234 or metrics["train_chips"] != chips or metrics["budget"] != budget:
                    raise ValueError(f"Unexpected student metrics metadata: {folder}")
                parsed = parse_student_history(history, metrics)
                target = "reference" if m == "supervised" else "teacher predictions"
                label = m if m == "supervised" else f"{m} KD"
                records = [{"epoch": k, "val_rmse": parsed["val_rmse"][k], "train_loss_mse": parsed["train_mse"][k],
                            "train_rmse": math.sqrt(parsed["train_mse"][k]), "lr_logged": parsed["lr"][k]}
                           for k in sorted(parsed["val_rmse"])]
                runs.append({
                    "training_period": period, "kind": "student", "model": m, "method_label": label,
                    "training_budget": budget, "training_chips": chips, "train_target": target,
                    "train_rmse_source": "exact epoch mean training MSE from history.json",
                    "log_file": str(folder / "history.json"), "checkpoint_epoch": parsed["best_epoch"],
                    "best_curve_epoch": parsed["best_epoch"], "best_val_rmse": min(parsed["val_rmse"].values()),
                    "points": records,
                })

    (output_dir / "learning_curves.json").write_text(json.dumps({"runs": runs}, indent=2) + "\n")
    with (output_dir / "learning_curves.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(("training_period", "kind", "model", "method_label", "training_budget", "training_chips",
                    "train_target", "epoch", "train_loss_mse", "train_rmse", "val_rmse", "lr_logged", "is_best_val_curve_point"))
        for run in runs:
            for p in run["points"]:
                w.writerow((run["training_period"], run["kind"], run["model"], run["method_label"], run["training_budget"],
                            run["training_chips"], run["train_target"], p["epoch"], p["train_loss_mse"], p["train_rmse"],
                            p["val_rmse"], p["lr_logged"], int(p["epoch"] == run["best_curve_epoch"])))
    print(f"Extracted {len(runs)} runs to {output_dir}", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("output_dir", type=Path); args = p.parse_args()
    extract_all(args.output_dir)


if __name__ == "__main__": main()
