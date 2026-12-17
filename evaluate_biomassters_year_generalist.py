"""Compare year-round and seasonal students across the same test seasons."""
import json
import math
from pathlib import Path

import torch
from hydra.utils import instantiate

from biomassters_kd import SEED, Student, fix_seed, student_bands
from biomassters_year_seasons import SEASONS
from evaluate_biomassters_year_seasons import DATA, RUN, config, evaluate

ROOT = Path.home() / "tessera-test"
PREVIOUS = ROOT / "results/biomassters_year_seasons_eval_01/results.json"
OUTPUT = ROOT / "data/runs/biomassters_year_generalist_eval_01"


def validate_entry(info, method, trained_on):
    expected_teacher = None if method == "supervised" else "terramind"
    expected_months = list(range(12)) if trained_on == "year" else list(SEASONS[trained_on])
    if (info["seed"] != SEED or info["season"] != trained_on or info["teacher"] != expected_teacher
            or info["training_months"] != expected_months or info["test_chips"] != 2773):
        raise ValueError(f"Unexpected student metadata: {method}_{trained_on}")


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3: raise RuntimeError("Less than 10 GiB GPU memory free")
    previous = json.loads(PREVIOUS.read_text())["results"]
    entries = {}
    for trained_on in (*SEASONS, "year"):
        budget = "full" if trained_on == "year" else trained_on
        for method in ("supervised", "terramind"):
            path = RUN / "students/students" / f"{method}_{budget}"
            info = json.loads((path / "metrics.json").read_text())
            validate_entry(info, method, trained_on)
            if not (path / "student_best.pth").is_file(): raise FileNotFoundError(path / "student_best.pth")
            entries[(method, trained_on)] = (path, info)
    if (DATA / "teacher/test_Data_list.csv").read_bytes() != (DATA / "students/test_Data_list.csv").read_bytes():
        raise ValueError("Common-season test chips changed")
    OUTPUT.mkdir(parents=True, exist_ok=False); fix_seed(SEED)
    results = {}; annual_sse = {m: 0. for m in ("supervised", "terramind")}; annual_pixels = {m: 0 for m in annual_sse}
    for test_season in SEASONS:
        cfg = config(test_season); test = instantiate(cfg, split="test")
        expected = previous[f"teacher_{test_season}"]
        if len(test.id_list) != 2773 or len(test) != expected["observations"]:
            raise ValueError(f"Test data changed for {test_season}")
        for trained_on in (*SEASONS, "year"):
            for method in ("supervised", "terramind"):
                path, info = entries[(method, trained_on)]
                key = f"{method}_{trained_on}_on_{test_season}"
                if trained_on == test_season:
                    item = dict(previous[f"{method}_{trained_on}"])
                    if (item["checkpoint"] != str(path / "student_best.pth")
                            or abs(item["pooled_pixel_rmse"] - float(info["test_rmse"])) > .0011):
                        raise ValueError(f"Saved seasonal evaluation differs: {key}")
                else:
                    model = Student(len(student_bands(cfg)))
                    model.load_state_dict(torch.load(path / "student_best.pth", map_location="cpu", weights_only=True), strict=True)
                    item = evaluate(model, test, cfg, student_bands(cfg), False, key)
                    item.update({"checkpoint": str(path / "student_best.pth"), "checkpoint_epoch": info["best_epoch"]})
                    del model
                    torch.cuda.empty_cache()
                if item["counts"] != expected["counts"] or item["observations"] != expected["observations"] or item["chip_count"] != 2773:
                    raise ValueError(f"Test pixels differ: {key}")
                if trained_on == "year":
                    annual_sse[method] += sum(item["raw_five_bin_squared_errors"])
                    annual_pixels[method] += sum(item["raw_five_bin_counts"])
                item.update({"training_scope": trained_on, "test_season": test_season, "method": method})
                results[key] = item
                with (OUTPUT / f"{key}.json").open("x") as f:
                    json.dump(item, f, indent=2); f.write("\n")
    for method in annual_sse:
        saved = entries[(method, "year")][1]["test_rmse"]
        if abs(math.sqrt(annual_sse[method] / annual_pixels[method]) - saved) > .0011:
            raise ValueError(f"Annual aggregate differs from saved test RMSE: {method}")
    with (OUTPUT / "results.json").open("x") as f:
        json.dump({"season_months": SEASONS, "evaluation": "all available observations, common test chips",
                   "results": results}, f, indent=2); f.write("\n")
    print(f"Saved {OUTPUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
