"""Evaluate one explicitly supplied checkpoint on the original BioMassters test views.

This driver covers deterministic test and biomass-bin regression only. It does not
produce residual samples or Monte Carlo dropout analyses.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SEASONS = ("winter", "spring", "summer", "autumn")
TEACHERS = ("ssl4eo", "dofa", "terramind", "resnet50", "convnext_xl")
FOLDS = tuple(f"random10_{i:02}" for i in range(2, 11))
STUDENT_BUDGETS = {
    "march": ("full", "random10", *FOLDS, "random50", "random50_02"),
    "spring": ("full", "random10", "median90", "random50", "random50_02", "p75_145", "p95_268"),
    "annual": ("full", "autumn", "winter", "spring", "summer", "matched_year"),
}
TEACHER_BUDGETS = {"march": ("original", "full", "random10", "median90", *FOLDS),
                   "spring": ("full", "random10", "median90", *FOLDS), "annual": ("full",)}
MONTHS = {"winter": [3, 4, 5], "spring": [6, 7, 8], "summer": [9, 10, 11], "autumn": [0, 1, 2]}



def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", required=True, choices=("teacher", "student"))
    p.add_argument("--model", required=True, choices=("supervised", *TEACHERS),
                   help="Teacher encoder, or student training method")
    p.add_argument("--mode", required=True, choices=("march", "spring", "annual"))
    p.add_argument("--budget", required=True, help="Training selection, independent of the test season")
    p.add_argument("--season", choices=(*SEASONS, "year"),
                   help="Annual test months; required for annual, not valid for spring")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path, help="Project root containing data/ and results/")
    p.add_argument("--run-root", required=True, type=Path, help="Isolated batch4 queue root")
    p.add_argument("--output", required=True, type=Path, help="New output directory; must not exist")
    args = p.parse_args(argv)
    if args.kind == "teacher":
        if args.model not in TEACHERS or args.budget not in TEACHER_BUDGETS[args.mode]:
            p.error("Invalid teacher model or training selection")
        if args.mode != "annual" and args.model != "terramind":
            p.error("Only TerraMind teachers were rerun for March and spring")
    elif args.model != "terramind" or args.budget not in STUDENT_BUDGETS[args.mode]:
        p.error("Invalid batch4 student model or training selection")
    if args.mode != "annual" and args.season is not None:
        p.error("--season is only valid for annual mode")
    if args.mode == "annual" and args.season is None:
        p.error("annual mode requires --season")
    return args


def teacher_view(root, mode, budget):
    data = root / "data"
    if mode == "annual": return data / "biomassters_year_seasons_01/teacher"
    if budget in FOLDS:
        phase = "one_month" if mode == "march" else "three_month"
        return data / "biomassters_terramind_folds_01" / phase / budget
    if mode == "spring": return data / "biomassters_3month_01" / budget
    return data / {"original": "biomassters_paper_01", "full": "biomassters_paper_01",
                   "random10": "biomassters_random10_teacher_train_01",
                   "median90": "biomassters_median90_train_01"}[budget]


def test_spec(args):
    """Build the original test view and load the original reference pixel counts."""
    from hydra.utils import instantiate
    from biomassters_kd import PANGAEA
    from evaluate_biomassters_three_month_bins import configuration
    from omegaconf import OmegaConf

    root = args.root
    paper_test = root / "data/biomassters_paper_01/test_Data_list.csv"
    if args.mode != "annual":
        if args.kind == "teacher":
            view = teacher_view(root, args.mode, args.budget)
        elif args.mode == "march":
            view = root / "data/biomassters_paper_01"
        else:
            view = root / "data/biomassters_3month_01/full"
        ready = json.loads((view / "ready.json").read_text())
        cfg = configuration(view, ready["statistics"])
        reference = json.loads((root / "results/biomassters_bin_rmse_01/results.json").read_text())["bin_counts"]
    else:
        base = root / "data/biomassters_year_seasons_01"
        view = base / "students"
        if (base / "teacher/test_Data_list.csv").read_bytes() != (view / "test_Data_list.csv").read_bytes():
            raise ValueError("Annual teacher and student test splits differ")
        ready = json.loads((view / "ready.json").read_text())
        teacher_ready = json.loads((base / "teacher/ready.json").read_text())
        if ready["statistics"] != teacher_ready["statistics"]:
            raise ValueError("Annual teacher and student normalization differs")
        cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
        cfg._target_ = "biomassters_year_seasons.AnnualBioMassters"
        cfg.root_path = str(view); cfg.multi_temporal = 1; cfg.temp = 6
        cfg.months = list(range(12)) if args.season == "year" else MONTHS[args.season]
        cfg.data_mean.optical = ready["statistics"]["mean"]
        cfg.data_std.optical = ready["statistics"]["std"]
        previous = json.loads((root / "results/biomassters_year_seasons_eval_01/results.json").read_text())["results"]
        seasons = SEASONS if args.season == "year" else (args.season,)
        reference = [sum(previous[f"teacher_{s}"]["raw_five_bin_counts"][i] for s in seasons) for i in range(5)]
    if (view / "test_Data_list.csv").read_bytes() != paper_test.read_bytes():
        raise ValueError("Test split differs from original paper test chips")
    dataset = instantiate(cfg, split="test")
    if len(dataset.id_list) != 2773 or (args.mode != "annual" and len(dataset) != 2773):
        raise ValueError("Unexpected test split size")
    if args.mode == "annual" and len({i for i, _ in dataset.observations}) != 2773:
        raise ValueError("Not every test chip has an observation")
    return cfg, dataset, reference


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def teacher_directory(args):
    phase = "year" if args.mode == "annual" else args.mode
    subset = args.model if phase == "year" and args.model != "terramind" else args.budget
    return args.run_root / phase / subset / args.model


def validate_teacher(args, omega, kd):
    directory = teacher_directory(args)
    checkpoint = args.checkpoint.resolve(strict=True)
    paths = list(directory.rglob("checkpoint__best.pth"))
    if (checkpoint.name != "checkpoint__best.pth" or not checkpoint.is_relative_to(args.run_root.resolve())
            or len(paths) != 1 or paths[0].resolve() != checkpoint):
        raise ValueError("Checkpoint is not the unique batch4 teacher for the requested selection")
    view = teacher_view(args.root, args.mode, args.budget)
    ready = json.loads((view / "ready.json").read_text())
    stats = ready["statistics"]
    config = omega.load(checkpoint.parent / "configs/config.yaml")
    enc_name, _, _, bands = kd.SPECS[args.model]
    expected_encoder = omega.load(kd.encoder_config_path(enc_name))
    expected_dataset = ("biomassters_year_seasons.AnnualBioMassters" if args.mode == "annual" else
                        "biomassters_three_month.ThreeMonthBioMassters" if args.mode == "spring" else
                        omega.load(kd.PANGAEA / "configs/dataset/biomassters.yaml")._target_)
    regular = args.budget != "original"
    if (config.batch_size != 4 or float(config.optimizer.lr) != 1e-5 or config.seed != 234
            or config.encoder._target_ != expected_encoder._target_
            or list(config.encoder.input_bands.optical) != list(bands)
            or config.dataset._target_ != expected_dataset or config.dataset.multi_temporal != 1 or config.dataset.temp != 6
            or Path(config.dataset.root_path).resolve() != view.resolve()
            or list(config.dataset.data_mean.optical) != stats["mean"]
            or list(config.dataset.data_std.optical) != stats["std"]
            or (config.task.trainer._target_ == "biomassters_regularization.EarlyStoppingRegTrainer") != regular):
        raise ValueError("Teacher checkpoint configuration does not match the requested batch4 protocol")
    if args.budget in FOLDS:
        manifest = args.root / "manifests/biomassters_random_seed234_01" / f"{args.budget}.json"
        chips = json.loads(manifest.read_text())["chip_ids"]
        with (view / "train_Data_list.csv").open(newline="") as f:
            ids = [row["chip_id"] for row in csv.DictReader(f)]
        months = [6] if args.mode == "march" else [6, 7, 8]
        if (ready["source_manifest_sha256"] != sha256(manifest) or ids != chips
                or ready["splits"] != {"train": len(chips), "val": 1640, "test": 2773}
                or ready["training_months"] != months or ready["evaluation_month"] != 6
                or ready["training_observations"] != len(chips) * len(months)):
            raise ValueError("Teacher fold view does not match its saved manifest")
    return checkpoint


def source_manifest(root, mode, budget):
    if mode == "march" or (mode == "spring" and budget.startswith("random50")):
        base = root / "manifests/biomassters_random_seed234_01"
    elif mode == "spring":
        name = "biomassters_3month_percentile_students_01" if budget.startswith("p") else "biomassters_3month_01/students"
        base = root / "data/runs" / name
    else:
        name = "biomassters_year_matched_01" if budget == "matched_year" else "biomassters_year_seasons_01/students"
        base = root / "data/runs" / name
    return base / f"{budget}.json"


def validate_student(args):
    phase = "year" if args.mode == "annual" else args.mode
    run = args.run_root / "kd" / phase
    student = run / "students" / f"terramind_{args.budget}"
    checkpoint = (student / "student_best.pth").resolve(strict=True)
    if not checkpoint.is_relative_to(args.run_root.resolve()) or checkpoint != args.checkpoint.resolve(strict=True):
        raise ValueError("Checkpoint is not the requested batch4 student")
    manifest = run / f"{args.budget}.json"
    hashes = json.loads((run / "manifest_hashes.json").read_text())
    if sha256(manifest) != hashes[args.budget] or manifest.read_bytes() != source_manifest(args.root, args.mode, args.budget).read_bytes():
        raise ValueError("Student manifest does not match the original selection")
    chips = json.loads(manifest.read_text())["chip_ids"]
    if not chips or len(chips) != len(set(chips)):
        raise ValueError("Invalid student manifest")
    info = json.loads((student / "metrics.json").read_text())
    if (info["method"] != "teacher_only_mse" or info["teacher"] != "terramind" or info["budget"] != args.budget
            or info["train_chips"] != len(chips) or info["seed"] != 234 or info["epochs"] != 50
            or info["batch_size"] != 8 or info["student"] != "mobilenetv3_large_075_fpn"
            or type(info["best_epoch"]) is not int or not 1 <= info["best_epoch"] <= 50
            or not math.isfinite(info["test_rmse"]) or info["test_rmse"] < 0
            or not math.isclose(info["test_mse"], info["test_rmse"] ** 2, rel_tol=1e-9, abs_tol=1e-9)):
        raise ValueError("Student metrics do not match the requested batch4 protocol")
    if args.mode == "spring" and (info["training_months"] != [6, 7, 8] or info["evaluation_month"] != 6
                                   or info["train_observations"] != 3 * len(chips)):
        raise ValueError("Student spring metrics do not match the requested protocol")
    if args.mode == "annual":
        season = args.budget if args.budget in SEASONS else "year"
        months = MONTHS[season] if season != "year" else list(range(12))
        if info["season"] != season or info["training_months"] != months or info["train_observations"] <= 0:
            raise ValueError("Student annual metrics do not match the requested protocol")
        if args.budget == "matched_year":
            selection = run / "selection.json"
            original = args.root / "data/runs/biomassters_year_matched_01/selection.json"
            indices = json.loads(selection.read_text())["indices"]
            if (sha256(selection) != hashes["selection"] or selection.read_bytes() != original.read_bytes()
                    or len(indices) != 20433 or len(set(indices)) != len(indices)
                    or info["train_observations"] != len(indices)
                    or info["sampled_observations_sha256"] != hashlib.sha256("\n".join(map(str, indices)).encode()).hexdigest()
                    or info["test_season"] != "spring" or info["validation_season"] != "spring"):
                raise ValueError("Matched annual observation selection differs")
    return info


def saved_rmse(args, info):
    if args.kind == "teacher":
        if args.mode == "annual" and args.season != "year": return None
        from evaluate_biomassters_subset_bins import read_test_rmse
        return read_test_rmse((teacher_directory(args) / "launcher.log").read_text(errors="replace"))
    if args.mode != "annual": return float(info["test_rmse"])
    test_season = ("spring" if args.budget == "matched_year" else
                   args.budget if args.budget in SEASONS else "year")
    return float(info["test_rmse"]) if args.season == test_season else None


def load_model(args, cfg):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from biomassters_kd import PANGAEA, SPECS, Student, encoder_config_path, student_bands

    if args.kind == "student":
        bands = student_bands(cfg)
        model = Student(len(bands))
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
        return model, bands, 224, None
    enc_name, _, _, bands = SPECS[args.model]
    enc = OmegaConf.load(encoder_config_path(enc_name)); enc.input_bands = {"optical": bands}
    weights = Path(enc.encoder_weights)
    enc.encoder_weights = str(weights if weights.is_absolute() else (PANGAEA / weights).resolve())
    model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(enc), finetune=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, bands, int(enc.input_size), int(checkpoint["epoch"])


def evaluate_spring(model, dataset, cfg, bands, teacher, input_size, reference):
    import torch
    from biomassters_kd import View, loader, preprocessor
    from evaluate_biomassters_bins import bin_sums
    from summarize_biomassters_bins import four_bins

    batch_size = 4 if teacher else 8
    data = loader(View(dataset, preprocessor(cfg, bands, input_size), list(range(len(dataset)))), batch_size)
    counts = torch.zeros(5, device="cuda", dtype=torch.int64)
    errors = torch.zeros(5, device="cuda", dtype=torch.float64)
    model = model.cuda().eval()
    with torch.inference_mode():
        for step, (image, target, _) in enumerate(data, 1):
            image = image.cuda(non_blocking=True); target = target.cuda(non_blocking=True)
            pred = model({"optical": image.unsqueeze(2)}, output_shape=(256, 256))[:, 0] if teacher else model(image)
            n, sse = bin_sums(pred, target); counts += n; errors += sse
            if step % 100 == 0 or step == len(data):
                print(f"test: {min(step * batch_size, len(dataset))}/{len(dataset)}", flush=True)
    counts = counts.cpu().tolist(); errors = errors.cpu().tolist()
    if counts != reference: raise ValueError("Test biomass-bin counts differ from original")
    merged, rmse = four_bins(counts, errors)
    return {"counts": merged, "bin_rmse": rmse, "pooled_pixel_rmse": math.sqrt(sum(errors) / sum(counts)),
            "raw_five_bin_counts": counts, "raw_five_bin_squared_errors": errors,
            "chip_count": len(dataset.id_list), "observations": len(dataset)}


def create_output(run_root, output):
    run_root = run_root.resolve(); output = output.resolve()
    allowed = run_root / "evaluations"
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError("Output must be below the isolated run_root/evaluations directory")
    output.mkdir(parents=True, exist_ok=False)


def main(argv=None):
    args = parse_args(argv)
    if not args.checkpoint.is_file(): raise FileNotFoundError(args.checkpoint)
    import torch
    from omegaconf import OmegaConf
    import biomassters_kd as kd
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if args.kind == "teacher":
        validate_teacher(args, OmegaConf, kd)
        info = None
    else:
        info = validate_student(args)
        provenance = json.loads((args.run_root / "kd" / ("year" if args.mode == "annual" else args.mode) / "provenance.json").read_text())
        import copy
        teacher_args = copy.copy(args)
        teacher_args.kind = "teacher"; teacher_args.model = "terramind"; teacher_args.budget = "full"
        teacher_args.checkpoint = Path(provenance["checkpoint"])
        checkpoint = validate_teacher(teacher_args, OmegaConf, kd)
        if sha256(checkpoint) != provenance["checkpoint_sha256"] or sha256(checkpoint.parent / "configs/config.yaml") != provenance["config_sha256"]:
            raise ValueError("Student teacher-cache provenance does not match its batch4 teacher")
        full = args.run_root / "kd" / ("year" if args.mode == "annual" else args.mode) / "full.json"
        full_ids = json.loads(full.read_text())["chip_ids"]
        if (full.read_bytes() != source_manifest(args.root, args.mode, "full").read_bytes()
                or hashlib.sha256("\n".join(full_ids).encode()).hexdigest() != provenance["train_ids_sha256"]):
            raise ValueError("Student teacher-cache training membership differs")
    expected_rmse = saved_rmse(args, info)
    kd.fix_seed(kd.SEED)
    cfg, dataset, reference = test_spec(args)
    if info is not None and info["student_bands"] != list(kd.student_bands(cfg)):
        raise ValueError("Saved student bands differ from evaluation bands")
    if info is not None and args.mode == "annual" and expected_rmse is not None:
        if info["test_chips"] != len(dataset.id_list) or info["test_observations"] != len(dataset):
            raise ValueError("Saved student test view differs")
    model, bands, input_size, epoch = load_model(args, cfg)
    teacher = args.kind == "teacher"
    if args.mode != "annual":
        result = evaluate_spring(model, dataset, cfg, bands, teacher, input_size, reference)
    else:
        from evaluate_biomassters_year_seasons import evaluate
        result = evaluate(model, dataset, cfg, bands, teacher, args.model, input_size)
        if result["raw_five_bin_counts"] != reference:
            raise ValueError("Test biomass-bin counts differ from original")
    if expected_rmse is not None and abs(result["pooled_pixel_rmse"] - expected_rmse) > .0011:
        raise ValueError("Recomputed test RMSE differs from saved test RMSE")
    if info is not None: epoch = info["best_epoch"]
    result["saved_test_rmse"] = expected_rmse
    result.update({"kind": args.kind, "model": args.model, "mode": args.mode, "season": args.season,
                   "budget": args.budget, "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint), "checkpoint_epoch": epoch,
                   "data_root": str(args.root.resolve()), "run_root": str(args.run_root.resolve()), "seed": kd.SEED})
    create_output(args.run_root, args.output)
    with (args.output / "results.json").open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print(f"Saved {args.output / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
