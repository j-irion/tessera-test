"""Pool saved seasonal pixel errors for the full-year supervised student."""
import json
import math
from pathlib import Path

from summarize_biomassters_bins import LABELS, four_bins

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/biomassters_year_generalist_eval_01/results.json"
REFERENCE = ROOT / "results/biomassters_year_seasons_eval_01/results.json"
OUTPUT = ROOT / "results/biomassters_year_supervised_bins_01/results.json"
OBSERVATIONS = {"winter": 5428, "spring": 8319, "summer": 8319, "autumn": 8006}


def summarize(data, reference):
    n = [0] * 5; sse = [0.] * 5; checkpoints = set(); epochs = set()
    for season, observations in OBSERVATIONS.items():
        item = data["results"][f"supervised_year_on_{season}"]
        ref = reference["results"][f"teacher_{season}"]
        counts = item["raw_five_bin_counts"]; errors = item["raw_five_bin_squared_errors"]
        if (item["method"] != "supervised" or item["training_scope"] != "year" or item["test_season"] != season
                or item["chip_count"] != 2773 or item["observations"] != observations
                or counts != ref["raw_five_bin_counts"] or sum(counts) != observations * 256 * 256):
            raise ValueError(f"Unexpected annual supervised test data: {season}")
        four_bins(counts, errors)
        n = [a + b for a, b in zip(n, counts)]; sse = [a + b for a, b in zip(sse, errors)]
        checkpoints.add(item["checkpoint"]); epochs.add(item["checkpoint_epoch"])
    if len(checkpoints) != 1 or len(epochs) != 1: raise ValueError("Seasonal results use different student checkpoints")
    counts, rmse = four_bins(n, sse); total = sum(counts)
    return {"student": "supervised", "training": "full year", "test_observations": sum(OBSERVATIONS.values()),
            "test_chips": 2773, "test_pixels": total, "overall_pixel_rmse": math.sqrt(sum(sse) / total),
            "bins": list(LABELS), "counts": counts, "bin_rmse": rmse,
            "raw_five_bin_counts": n, "raw_five_bin_squared_errors": sse,
            "checkpoint": next(iter(checkpoints)), "checkpoint_epoch": next(iter(epochs)),
            "note": "Pooled over available test chip-month pixels; images from the same chip share the reference map."}


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    data = json.loads(SOURCE.read_text()); reference = json.loads(REFERENCE.read_text())
    result = summarize(data, reference)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as f: json.dump(result, f, indent=2); f.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
