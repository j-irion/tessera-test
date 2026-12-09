"""Combine the 300--400 and 400+ bins using pixel counts and squared errors."""
import argparse
import json
import math
import statistics
from pathlib import Path


LABELS = ("0_to_below_100", "100_to_below_200", "200_to_below_300", "300_plus")
METHODS = ("supervised", "ssl4eo", "dofa", "terramind")


def four_bins(counts, squared_errors):
    if len(counts) != 5 or len(squared_errors) != 5:
        raise ValueError("Expected the five original bins")
    n = list(counts[:3]) + [counts[3] + counts[4]]
    sse = list(squared_errors[:3]) + [squared_errors[3] + squared_errors[4]]
    if any(v <= 0 for v in n) or any(not math.isfinite(v) or v < 0 for v in sse):
        raise ValueError("Invalid bin counts or squared errors")
    return n, [math.sqrt(s / c) for s, c in zip(sse, n)]


def summarize(data, plan):
    common_counts = None
    teachers = {}; students = {}
    for group, dest in ((data["teachers_regularized"], teachers), (data["students"], students)):
        for name, result in group.items():
            counts, rmse = four_bins(result["counts"], result["squared_error_sums"])
            if common_counts is None:
                common_counts = counts
            if counts != common_counts:
                raise ValueError(f"Reference pixel counts differ: {name}")
            dest[name] = rmse
    if len(teachers) != 3 or len(students) != 52:
        raise ValueError("Expected three teachers and 52 students")
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for group, budgets in (("full", ["full"]), ("random50", plan["random50_partition"]), ("random10", plan["random10_partition"])):
            vals = list(zip(*(students[f"{method}_{budget}"] for budget in budgets)))
            summary[method][group] = {"n": len(budgets), "mean": [statistics.mean(x) for x in vals],
                "sample_sd": [statistics.stdev(x) for x in vals] if len(budgets) > 1 else None}
    total = sum(common_counts)
    return {"bins": list(LABELS), "counts": common_counts,
            "percent": [100*x/total for x in common_counts], "test_pixels": total,
            "test_chips": data["test_chips"], "teachers_regularized": teachers,
            "students": students, "student_summary": summary}


def main():
    parser = argparse.ArgumentParser()
    root = Path.home() / "tessera-test/data/runs"
    parser.add_argument("--source", type=Path, default=root / "biomassters_bin_rmse_01/results.json")
    parser.add_argument("--plan", type=Path, default=root / "biomassters_kd_random_seed234_01/replication_plan.json")
    parser.add_argument("--output", type=Path, default=root / "biomassters_bin_rmse_01/four_bins.json")
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(f"Refusing to overwrite {args.output}")
    result = summarize(json.loads(args.source.read_text()), json.loads(args.plan.read_text()))
    with args.output.open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print(json.dumps({k: result[k] for k in ("bins", "counts", "percent", "test_pixels", "teachers_regularized", "student_summary")}, indent=2), flush=True)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
