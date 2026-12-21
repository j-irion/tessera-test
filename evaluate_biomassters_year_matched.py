"""Evaluate matched-budget year-round students across all seasons."""
import hashlib
import json
from pathlib import Path

import torch
from hydra.utils import instantiate

from biomassters_kd import SEED, Student, fix_seed, student_bands
from biomassters_year_seasons import SEASONS
from evaluate_biomassters_year_seasons import config, evaluate
from prepare_biomassters_year_matched import OUTPUT as RUN, QUOTAS

ROOT = Path.home() / "tessera-test"
PREVIOUS = ROOT / "results/biomassters_year_seasons_eval_01/results.json"
OUTPUT = ROOT / "data/runs/biomassters_year_matched_eval_01"


def validate_metrics(info, method, selection_hash):
    if (info["method"] != ("supervised_mse" if method == "supervised" else "teacher_only_mse")
            or info["teacher"] != (None if method == "supervised" else "terramind")
            or info["budget"] != "matched_year" or info["season"] != "year" or info["seed"] != SEED
            or info["train_chips"] != 6951 or info["train_observations"] != sum(QUOTAS.values())
            or info["epochs"] != 50 or info["batch_size"] != 8 or info["training_months"] != list(range(12))
            or info["validation_season"] != "spring" or info["test_season"] != "spring"
            or info["validation_chips"] != 1403 or info["validation_observations"] != 4209
            or info["test_chips"] != 2773 or info["test_observations"] != 8319
            or info["sampled_observations_sha256"] != selection_hash):
        raise ValueError(f"Unexpected matched-budget student metadata: {method}")


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free")
    plan = json.loads((RUN / "replication_plan.json").read_text()); selection_path = RUN / "selection.json"
    if hashlib.sha256(selection_path.read_bytes()).hexdigest() != plan["selection_sha256"]:
        raise ValueError("Matched observation selection checksum mismatch")
    selection = json.loads(selection_path.read_text())
    selected_hash = hashlib.sha256("\n".join(map(str, selection["indices"])).encode()).hexdigest()
    previous = json.loads(PREVIOUS.read_text())["results"]; entries = {}
    for method in ("supervised", "terramind"):
        run = RUN / "students" / f"{method}_matched_year"; info = json.loads((run / "metrics.json").read_text())
        validate_metrics(info, method, selected_hash)
        if not (run / "student_best.pth").is_file(): raise FileNotFoundError(run / "student_best.pth")
        entries[method] = (run, info)
    OUTPUT.mkdir(parents=True, exist_ok=False); fix_seed(SEED); results = {}
    for season in SEASONS:
        cfg = config(season); test = instantiate(cfg, split="test"); expected = previous[f"teacher_{season}"]
        if len(test.id_list) != 2773 or len(test) != expected["observations"]:
            raise ValueError(f"Test data changed for {season}")
        for method in entries:
            run, info = entries[method]; model = Student(len(student_bands(cfg)))
            model.load_state_dict(torch.load(run / "student_best.pth", map_location="cpu", weights_only=True), strict=True)
            key = f"{method}_on_{season}"; item = evaluate(model, test, cfg, student_bands(cfg), False, key)
            if item["counts"] != expected["counts"] or item["observations"] != expected["observations"] or item["chip_count"] != 2773:
                raise ValueError(f"Test pixels differ: {key}")
            if season == "spring" and abs(item["pooled_pixel_rmse"] - float(info["test_rmse"])) > .0011:
                raise ValueError(f"Spring result differs from saved test RMSE: {key}")
            item.update({"checkpoint": str(run / "student_best.pth"), "checkpoint_epoch": info["best_epoch"]})
            results[key] = item
            with (OUTPUT / f"{key}.json").open("x") as f:
                json.dump(item, f, indent=2); f.write("\n")
            del model
            torch.cuda.empty_cache()
    with (OUTPUT / "results.json").open("x") as f:
        json.dump({"season_months": SEASONS, "evaluation": "all available observations, common test chips",
                   "spring_primary": True, "selection_sha256": plan["selection_sha256"], "results": results}, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
