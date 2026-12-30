"""Isolated TerraMind KD reruns using the saved BioMassters student selections."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path

ROOT = Path.home() / "tessera-test"
DATA = ROOT / "data"
RANDOM = ROOT / "manifests/biomassters_random_seed234_01"
RUNS = DATA / "runs"
BUDGETS = {
    "march": ("full", "random10", *(f"random10_{i:02}" for i in range(2, 11)), "random50", "random50_02"),
    "spring": ("full", "random10", "median90", "random50", "random50_02", "p75_145", "p95_268"),
    "year": ("full", "autumn", "winter", "spring", "summer", "matched_year"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source(phase, budget):
    if phase == "march" or (phase == "spring" and budget.startswith("random50")):
        return RANDOM
    if phase == "spring":
        name = "biomassters_3month_percentile_students_01" if budget.startswith("p") else "biomassters_3month_01/students"
    else:
        name = "biomassters_year_matched_01" if budget == "matched_year" else "biomassters_year_seasons_01/students"
    return RUNS / name


def checked_manifest(directory, budget, chips):
    path = directory / (budget + ".json")
    data = path.read_bytes()
    plan_path = directory / "replication_plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        entry = plan.get("subsets", {}).get(budget)
        if entry and hashlib.sha256(data).hexdigest() != entry["manifest_sha256"]:
            raise ValueError(f"Manifest checksum mismatch: {path}")
    values = json.loads(data)["chip_ids"]
    if not values or len(set(values)) != len(values) or not set(values) <= set(chips):
        raise ValueError(f"Invalid manifest membership: {path}")
    if budget in ("full", "autumn", "winter", "spring", "summer", "matched_year") and values != chips:
        raise ValueError(f"Full training membership/order mismatch: {path}")
    return data


def teacher_contract(checkpoint, output_root, phase, teacher_data, kd, OmegaConf):
    teacher_dir = output_root / phase / "full" / "terramind"
    checkpoint = checkpoint.resolve(strict=True)
    if not checkpoint.is_relative_to(teacher_dir.resolve()) or checkpoint.name != "checkpoint__best.pth":
        raise ValueError("Teacher checkpoint must be under the new phase/full/terramind directory")
    found = list(teacher_dir.rglob("checkpoint__best.pth"))
    if len(found) != 1 or found[0].resolve() != checkpoint:
        raise ValueError("Expected exactly one fresh full-data TerraMind checkpoint")
    config_path = checkpoint.parent / "configs/config.yaml"
    config = OmegaConf.load(config_path)
    expected_encoder = OmegaConf.load(kd.encoder_config_path("terramind_large"))
    if (config.batch_size != 4 or float(config.optimizer.lr) != 1e-5
            or config.encoder._target_ != expected_encoder._target_
            or Path(config.dataset.root_path).resolve() != teacher_data.resolve()):
        raise ValueError("Teacher config does not match the full-data batch4 TerraMind protocol")
    return checkpoint, config_path


def validate_teacher_preprocessing(teacher, cache):
    fields = ("_target_", "multi_temporal", "temp")
    if any(getattr(teacher, name) != getattr(cache, name) for name in fields):
        raise ValueError("Teacher dataset temporal protocol differs from cache")
    if teacher.get("months") != cache.get("months"):
        raise ValueError("Teacher dataset month selection differs from cache")
    for name in ("bands", "data_mean", "data_std"):
        if list(getattr(teacher, name).optical) != list(getattr(cache, name).optical):
            raise ValueError(f"Teacher dataset {name} differs from cache")


def prepare_manifests(run, phase, chips):
    for budget in BUDGETS[phase]:
        data = checked_manifest(source(phase, budget), budget, chips)
        (run / (budget + ".json")).write_bytes(data)
    if phase == "year":
        old = source(phase, "matched_year")
        selection = old / "selection.json"
        plan = json.loads((old / "replication_plan.json").read_text())
        if digest(selection) != plan["selection_sha256"]:
            raise ValueError("Matched selection checksum mismatch")
        (run / "selection.json").write_bytes(selection.read_bytes())
    hashes = {b: digest(run / (b + ".json")) for b in BUDGETS[phase]}
    if phase == "year":
        hashes["selection"] = digest(run / "selection.json")
    (run / "manifest_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")


def validate_manifests(run, phase, chips):
    hashes = json.loads((run / "manifest_hashes.json").read_text())
    for budget in BUDGETS[phase]:
        path = run / (budget + ".json")
        if digest(path) != hashes[budget] or path.read_bytes() != checked_manifest(source(phase, budget), budget, chips):
            raise ValueError(f"Saved manifest changed: {budget}")
    if phase == "year" and digest(run / "selection.json") != hashes["selection"]:
        raise ValueError("Saved matched selection changed")


def matched_indices(run, raw, chips, kd):
    selection = json.loads((run / "selection.json").read_text())
    indices = selection["indices"]
    if (selection["training_observation_sha256"] != kd.hash_annual_observations(raw)
            or len(indices) != 20433 or len(set(indices)) != len(indices)
            or any(type(i) is not int or i < 0 or i >= len(raw) for i in indices)):
        raise ValueError("Invalid matched annual observations")
    tokens = [f"{chips[raw.observations[i][0]]}:{raw.observations[i][1]:02d}" for i in indices]
    if tokens != selection["chip_months"] or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != selection["selected_observation_sha256"]:
        raise ValueError("Matched annual observation order changed")
    return indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cache", "train"))
    parser.add_argument("--phase", required=True, choices=BUDGETS)
    parser.add_argument("--kind", help="Saved student budget/season; required for train")
    parser.add_argument("--teacher-checkpoint", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path, help="New overall batch4 run root")
    args = parser.parse_args()
    if not args.output_root.is_absolute(): parser.error("--output-root must be absolute")
    if args.action == "train" and args.kind not in BUDGETS[args.phase]: parser.error("Invalid --kind for phase")
    if args.action == "cache" and args.kind is not None: parser.error("--kind is only valid for train")

    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import biomassters_kd as kd

    teacher_data = {"march": DATA / "biomassters_paper_01", "spring": DATA / "biomassters_3month_01/full",
                    "year": DATA / "biomassters_year_seasons_01/teacher"}[args.phase]
    student_data = DATA / "biomassters_year_seasons_01/students" if args.phase == "year" else teacher_data
    root = args.output_root.resolve()
    checkpoint, config_path = teacher_contract(args.teacher_checkpoint, root, args.phase, teacher_data, kd, OmegaConf)
    checkpoint_hash, config_hash = digest(checkpoint), digest(config_path)
    kd.TEACHERS = root / args.phase / "full"
    kd.RUN = root / "kd" / args.phase
    if not kd.RUN.resolve().is_relative_to(root) or (root / "kd").is_symlink() or kd.RUN.is_symlink():
        raise ValueError("KD output must remain inside the new run root")
    cfg = kd.configurations()
    if args.phase == "spring": cfg._target_ = "biomassters_three_month.ThreeMonthBioMassters"
    if args.phase == "year": cfg._target_ = "biomassters_year_seasons.AnnualBioMassters"
    cfg.root_path = str(student_data)
    stats = json.loads((student_data / "ready.json").read_text())["statistics"]
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    raw = instantiate(cfg, split="train"); chips = kd.ids(raw)
    teacher_cfg = OmegaConf.load(config_path).dataset
    validate_teacher_preprocessing(teacher_cfg, cfg)
    teacher_raw = instantiate(teacher_cfg, split="train")
    if chips != kd.ids(teacher_raw) or len(chips) != len(set(chips)):
        raise ValueError("Teacher and student full training membership differs")
    if args.phase == "year" and kd.hash_annual_observations(raw) != kd.hash_annual_observations(teacher_raw):
        raise ValueError("Teacher and student annual observations differ")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    kd.fix_seed(kd.SEED)
    provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
                  "config_sha256": config_hash, "train_ids_sha256": kd.hash_ids(chips)}
    if args.action == "cache":
        kd.RUN.mkdir(parents=True, exist_ok=False)
        prepare_manifests(kd.RUN, args.phase, chips)
        (kd.RUN / "teacher_config.yaml").write_bytes(config_path.read_bytes())
        # Relative pretrained-weight paths in Pangaea configs resolve from its checkout.
        with contextlib.chdir(getattr(kd, "PANGAEA", Path.cwd())):
            kd.cache_teacher("terramind", cfg, three_month=args.phase == "spring", annual=args.phase == "year")
        if digest(checkpoint) != checkpoint_hash or digest(config_path) != config_hash:
            raise ValueError("Teacher changed while generating cache")
        (kd.RUN / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    else:
        if (kd.RUN / "students" / f"terramind_{args.kind}").exists():
            raise FileExistsError("Student output already exists")
        if json.loads((kd.RUN / "provenance.json").read_text()) != provenance or digest(kd.RUN / "teacher_config.yaml") != config_hash:
            raise ValueError("Teacher cache provenance mismatch")
        validate_manifests(kd.RUN, args.phase, chips)
        kwargs = {}
        if args.phase == "spring": kwargs["three_month"] = True
        if args.phase == "year":
            if args.kind == "matched_year":
                kwargs.update(annual=True, observation_indices=matched_indices(kd.RUN, raw, chips, kd), eval_season="spring")
            elif args.kind == "full": kwargs["annual"] = True
            else: kwargs["season"] = args.kind
        kd.train("terramind", args.kind, cfg, **kwargs)


if __name__ == "__main__":
    main()
