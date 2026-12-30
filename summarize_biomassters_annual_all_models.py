"""Pool all completed BioMassters models evaluated across the full test year."""
import json
import math
from pathlib import Path

from summarize_biomassters_bins import LABELS, four_bins
from summarize_biomassters_annual_student_bins import OBSERVATIONS

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/biomassters_year_all_models_02/results.json"


def pool(items, reference):
    n = [0] * 5; sse = [0.] * 5; checkpoints = set(); epochs = set()
    for season, observations in OBSERVATIONS.items():
        item, ref = items[season], reference[season]
        counts = item["raw_five_bin_counts"]; errors = item["raw_five_bin_squared_errors"]
        if (counts != ref["raw_five_bin_counts"] or item["chip_count"] != 2773
                or item["observations"] != observations or sum(counts) != observations * 256 * 256):
            raise ValueError(f"Annual test observations or pixels differ: {season}")
        _, bins = four_bins(counts, errors)
        rmse = math.sqrt(sum(errors) / sum(counts))
        if abs(rmse - item["pooled_pixel_rmse"]) > .0011 or any(abs(a-b) > .0011 for a,b in zip(bins, item["bin_rmse"])):
            raise ValueError(f"Saved seasonal metrics differ: {season}")
        n = [a + b for a,b in zip(n,counts)]; sse = [a + b for a,b in zip(sse,errors)]
        if "checkpoint" in item: checkpoints.add(item["checkpoint"]); epochs.add(item["checkpoint_epoch"])
    if len(checkpoints) > 1 or len(epochs) > 1: raise ValueError("Seasons use different checkpoints")
    counts, rmse = four_bins(n,sse)
    return {"counts": counts, "bin_rmse": rmse, "overall_pixel_rmse": math.sqrt(sum(sse) / sum(n)),
            "raw_five_bin_counts": n, "raw_five_bin_squared_errors": sse}


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    reference_data=json.loads((ROOT / "results/biomassters_year_seasons_eval_01/results.json").read_text())["results"]
    reference={s:reference_data[f"teacher_{s}"] for s in OBSERVATIONS}
    generalist=json.loads((ROOT / "results/biomassters_year_generalist_eval_01/results.json").read_text())["results"]
    matched=json.loads((ROOT / "results/biomassters_year_matched_eval_01/results.json").read_text())["results"]
    coverage=json.loads((ROOT / "manifests/biomassters_year_seasons_01/coverage.json").read_text())["splits"]["train"]
    rows=[]
    def add(model, kind, training, images, items, expected=None):
        result=pool(items,reference)
        if expected is not None and abs(result["overall_pixel_rmse"]-expected) > .0011:
            raise ValueError(f"Annual aggregate differs from saved RMSE: {model}/{training}")
        rows.append({"model":model,"kind":kind,"training_scope":training,"training_images":images,**result})
    add("TerraMind", "teacher", "full year", coverage["observations"], reference)
    for model in ("ssl4eo", "dofa", "resnet50", "convnext_xl"):
        folder = "biomassters_year_cnn_siena_01" if model in ("resnet50", "convnext_xl") else "biomassters_year_teachers_siena_batch8_01"
        entry=json.loads((ROOT / f"results/{folder}/{model}.json").read_text())
        if entry["model"] != model or entry["seed"] != 234: raise ValueError(f"Unexpected annual teacher: {model}")
        add({"ssl4eo":"SSL4EO","dofa":"DOFA","resnet50":"ResNet-50","convnext_xl":"ConvNeXt-XL"}[model], "teacher", "full year", coverage["observations"], entry["seasons"], entry["overall_pixel_rmse"])
    for model,name in (("supervised","Supervised"),("terramind","TerraMind KD")):
        metric=json.loads((ROOT / f"results/biomassters_year_generalist_eval_01/{model}_full_metrics.json").read_text())
        if (metric["season"] != "year" or metric["seed"] != 234 or metric["train_observations"] != coverage["observations"]
                or metric["teacher"] != (None if model == "supervised" else "terramind")):
            raise ValueError(f"Unexpected annual student metadata: {model}")
        items={s:generalist[f"{model}_year_on_{s}"] for s in OBSERVATIONS}
        add(name,"student","full year",coverage["observations"],items,metric["test_rmse"])
        metric=json.loads((ROOT / f"results/biomassters_year_matched_eval_01/{model}_metrics.json").read_text())
        if (metric["season"] != "year" or metric["seed"] != 234 or metric["train_observations"] != 20433
                or metric["teacher"] != (None if model == "supervised" else "terramind")):
            raise ValueError(f"Unexpected matched-budget student metadata: {model}")
        items={s:matched[f"{model}_on_{s}"] for s in OBSERVATIONS}
        if abs(items["spring"]["pooled_pixel_rmse"]-metric["test_rmse"]) > .0011: raise ValueError("Matched-budget spring RMSE differs")
        add(name,"student","year, spring-matched",20433,items)
        for season in OBSERVATIONS:
            items={s:generalist[f"{model}_{season}_on_{s}"] for s in OBSERVATIONS}
            if any(x["training_scope"] != season or x["method"] != model for x in items.values()):
                raise ValueError(f"Unexpected seasonal student metadata: {model}/{season}")
            add(name,"student",season,coverage["seasons"][season]["observations"],items)
    expected_counts=rows[0]["counts"]
    if any(row["counts"] != expected_counts for row in rows): raise ValueError("Pooled test bin counts differ")
    result={"test_scope":"all available annual observations", "test_chips":2773, "test_observations":30072,
            "bins":list(LABELS), "counts":expected_counts, "models":rows,
            "note":"Pooled pixel RMSE; repeated chip-months share reference maps."}
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with OUTPUT.open("x") as f: json.dump(result,f,indent=2); f.write("\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__": main()
