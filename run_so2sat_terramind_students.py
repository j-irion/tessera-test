#!/usr/bin/env python3
"""Reproduce the paper's So2Sat TerraMind students with a new teacher."""

import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple


class StudentRun(NamedTuple):
    name: str
    budget: int
    alpha: float
    manifest: Path
    reference: Path
    cache_name: str
    warm_cache: bool = False


def student_runs(home, output):
    runs = home / "pangaea-runs"
    data = home / "data/geobench/manifests"
    full = runs / "kd-t8-full-seed234"
    subset = runs / "kd-t8-subsets-seed234"
    replicate = runs / "kd-t8-replicates-seed234"
    full_manifest = full / "mso2sat_full19k_indices.json"
    result = [
        StudentRun("full/soft", 19000, 0, full_manifest, full / "soft/mso2sat/terramind/metrics.json", "full.pt"),
        StudentRun("full/alpha05", 19000, 0.5, full_manifest, full / "alpha05/mso2sat/terramind/metrics.json", "full.pt", True),
    ]
    for fraction, count, folds in (("50pct", 9500, 2), ("10pct", 1900, 10)):
        for fold in range(folds):
            if fold == 0:
                manifest = data / f"kd_plan_subsets_seed234/{fraction}.json"
                reference = subset / f"{fraction}/mso2sat/terramind/metrics.json"
            else:
                manifest = data / f"kd_replicate_folds_seed234/{fraction}-fold{fold:02}.json"
                reference = replicate / f"mso2sat/terramind/{fraction}-fold{fold:02}/metrics.json"
            name = f"random/{fraction}-fold{fold:02}"
            result.append(StudentRun(name, count, 0, manifest, reference, f"{fraction}-fold{fold:02}.pt"))
    selected = output / "selection"
    guided = [
        ("cs-10pct", 1904, selected / "silhouette-selection/mso2sat/terramind/top10.json", runs / "kd-t8-silhouette-selection-seed234/top/mso2sat/terramind/metrics.json"),
        ("sp-10pct", 1904, selected / "softlabel-kmeans-selection/mso2sat/terramind/prototype10.json", runs / "kd-t8-softlabel-kmeans-seed234/mso2sat/terramind/metrics.json"),
        ("cs-50pct", 9497, selected / "selections50/cs/mso2sat/terramind/selected_indices.json", runs / "kd-t8-cs-sp-50pct-seed234/training/cs/mso2sat/terramind/metrics.json"),
        ("sp-50pct", 9497, selected / "selections50/sp/mso2sat/terramind/selected_indices.json", runs / "kd-t8-cs-sp-50pct-seed234/training/sp/mso2sat/terramind/metrics.json"),
    ]
    result.extend(StudentRun(f"guided/{name}", count, 0, manifest, reference, f"{name}.pt") for name, count, manifest, reference in guided)
    return result


def read_indices(path, count):
    value = json.loads(path.read_text())
    indices = value["indices"]
    if len(indices) != count or len(set(indices)) != count or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in indices):
        raise ValueError(f"Invalid {count}-sample manifest: {path}")
    return indices


def check_references(home, output):
    runs = student_runs(home, output)
    if len(runs) != 18:
        raise ValueError("Expected exactly 18 student runs")
    nested = json.loads((home / "data/geobench/manifests/mSo2Sat_nested_seed234.json").read_text())
    full = read_indices(runs[0].manifest, 19000)
    if full != nested["budget_indices"]["19000"]:
        raise ValueError("Full student manifest differs from the original 19k teacher split")
    full_set = set(full)
    for fraction, count, expected in (("50pct", 9500, 2), ("10pct", 1900, 10)):
        selected = [read_indices(s.manifest, count) for s in runs if s.name.startswith(f"random/{fraction}-")]
        if len(selected) != expected or len(set().union(*map(set, selected))) != 19000 or set().union(*map(set, selected)) != full_set:
            raise ValueError(f"Original {fraction} manifests do not partition the full training split")
        fold0 = home / f"data/geobench/manifests/kd_replicate_folds_seed234/{fraction}-fold00.json"
        if read_indices(fold0, count) != selected[0]:
            raise ValueError(f"The original {fraction} baseline and fold00 orders differ")

    original_teacher = home / "pangaea-runs/so2sat-terramind-large-nested-n19000/20260916_154634_b7bc23_terramind_large_mso2sat_cls_linear_so2sat_scaling/checkpoint__best.pth"
    bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    for spec in runs:
        saved = json.loads(spec.reference.read_text())
        expected = {"teacher_checkpoint": str(original_teacher), "teacher_encoder": "terramind_large_mso2sat",
                    "budget": spec.budget, "seed": 234, "student": "mobilenetv3_large_075", "student_input_bands": bands,
                    "epochs": 50, "batch_size": 8, "optimizer": "AdamW", "learning_rate": 1e-4,
                    "learning_rate_schedule": "pangaea_multistep", "temperature": 8, "hard_label_weight": spec.alpha}
        differences = [key for key, value in expected.items() if saved.get(key) != value]
        if differences:
            raise ValueError(f"Original {spec.name} settings differ: {', '.join(differences)}")
        old_manifest = Path(saved["train_indices_manifest"])
        old_indices = read_indices(old_manifest, spec.budget)
        if not set(old_indices) <= full_set:
            raise ValueError(f"Original {spec.name} manifest is not within the teacher training split")
        if not spec.name.startswith("guided/") and old_indices != read_indices(spec.manifest, spec.budget):
            raise ValueError(f"Original {spec.name} used a different ordered manifest")
        log = (spec.reference.parent / "launcher.log").read_text(errors="replace")
        expected_cache = "using cached teacher logits:" if spec.warm_cache else "caching teacher logits:"
        if expected_cache not in log:
            raise ValueError(f"Original {spec.name} cache behavior is not as expected")
    return runs, full_set


def validate_metrics(spec, result, teacher):
    expected = {"teacher_checkpoint": str(teacher.resolve()), "teacher_encoder": "terramind_large_mso2sat",
                "train_indices_manifest": str(spec.manifest.resolve()), "budget": spec.budget, "seed": 234,
                "student": "mobilenetv3_large_075", "student_input_bands": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"],
                "epochs": 50, "batch_size": 8, "optimizer": "AdamW",
                "learning_rate": 1e-4, "learning_rate_schedule": "pangaea_multistep", "temperature": 8,
                "hard_label_weight": spec.alpha}
    differences = [key for key, value in expected.items() if result.get(key) != value]
    accuracy = result.get("test", {}).get("accuracy")
    if differences or not isinstance(accuracy, (int, float)) or not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError(f"Invalid new {spec.name} metrics: {differences}")
    return accuracy


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wait_for_gpu():
    code = "import torch; assert torch.cuda.is_available(); f,t=torch.cuda.mem_get_info(); assert f>=35*1024**3 and f>=0.9*t"
    while subprocess.run([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        print("GPU unavailable or busy; retrying in five minutes.", flush=True)
        time.sleep(300)


def run_logged(command, path):
    with path.open("x") as log:
        print("Command:", *command, file=log, flush=True)
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def check_environment(output, teacher, identity):
    subprocess.run(["sha256sum", "--check", "--status", str(output / "pinned_inputs.sha256")], check=True)
    if file_identity(teacher) != identity:
        raise RuntimeError("The matched teacher checkpoint changed during the pipeline")
    if shutil.disk_usage(output).free < 15 * 1024**3:
        raise RuntimeError("Less than 15 GiB free; stopping before the next experiment")


def run_student(spec, teacher, output, identity, full_set):
    check_environment(output, teacher, identity)
    if not set(read_indices(spec.manifest, spec.budget)) <= full_set:
        raise ValueError(f"{spec.name} includes samples outside the teacher training split")
    cache = output / "teacher-logits" / spec.cache_name
    if cache.exists() != spec.warm_cache:
        raise ValueError(f"Unexpected cache state for {spec.name}: {cache}")
    destination = output / "students" / spec.name
    destination.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", "pangaea/terramind_mso2sat_kd.py", "--budget", str(spec.budget),
               "--seed", "234", "--teacher-checkpoint", str(teacher), "--teacher-encoder", "terramind_large_mso2sat",
               "--train-indices-manifest", str(spec.manifest), "--teacher-logit-cache", str(cache),
               "--output-dir", str(destination), "--epochs", "50", "--batch-size", "8", "--learning-rate", "1e-4",
               "--learning-rate-schedule", "pangaea_multistep", "--workers", "4", "--temperature", "8",
               "--hard-label-weight", str(spec.alpha)]
    wait_for_gpu()
    check_environment(output, teacher, identity)
    print(f"Starting {spec.name}: budget={spec.budget} alpha={spec.alpha}", flush=True)
    run_logged(command, destination / "launcher.log")
    metrics = json.loads((destination / "metrics.json").read_text())
    accuracy = validate_metrics(spec, metrics, teacher)
    log = (destination / "launcher.log").read_text(errors="replace")
    expected_cache = "using cached teacher logits:" if spec.warm_cache else "caching teacher logits:"
    if expected_cache not in log:
        raise ValueError(f"Unexpected cache behavior for {spec.name}")
    history = json.loads((destination / "history.json").read_text())
    if [row.get("epoch") for row in history] != list(range(1, 51)) or not (destination / "student_best.pth").is_file():
        raise ValueError(f"Missing history or best checkpoint for {spec.name}")
    print(f"Completed {spec.name}: test accuracy {accuracy:.6f}", flush=True)
    return accuracy


def execute(home, output, teacher):
    runs, full_set = check_references(home, output)
    teacher = teacher.resolve(strict=True)
    identity = file_identity(teacher)
    digest = sha256(teacher)
    (output / "teacher_sha256.txt").write_text(f"{digest}  {teacher}\n")
    (output / "teacher-logits").mkdir(exist_ok=False)
    results = {}
    for spec in runs[:14]:
        results[spec.name] = run_student(spec, teacher, output, identity, full_set)
    wait_for_gpu()
    check_environment(output, teacher, identity)
    print("Creating new teacher-guided 10% and 50% selections.", flush=True)
    run_logged([sys.executable, str(home / "tessera-test/so2sat_teacher_analyses.py"), "selection", str(teacher), str(output / "selection")], output / "selection.log")
    for spec in runs[14:]:
        results[spec.name] = run_student(spec, teacher, output, identity, full_set)
    if file_identity(teacher) != identity or sha256(teacher) != digest:
        raise RuntimeError("The matched teacher checkpoint changed during the pipeline")
    summary = {"teacher_checkpoint": str(teacher), "teacher_sha256": digest, "seed": 234, "test_accuracy": results}
    for fraction, count in (("50pct", 2), ("10pct", 10)):
        values = [results[f"random/{fraction}-fold{fold:02}"] for fold in range(count)]
        summary[f"random_{fraction}"] = {"n": count, "mean_accuracy": statistics.mean(values), "sample_sd": statistics.stdev(values)}
    (output / "student_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    wait_for_gpu()
    check_environment(output, teacher, identity)
    print("Recomputing the So2Sat TerraMind Figure 3 representation metrics.", flush=True)
    run_logged([sys.executable, str(home / "tessera-test/so2sat_teacher_analyses.py"), "representation", str(teacher), str(output)], output / "representation.log")
    print("All 18 matched-teacher student runs and representation evaluation completed.", flush=True)


def main():
    home = Path.home()
    if len(sys.argv) == 3 and sys.argv[1] == "preflight":
        check_references(home, Path(sys.argv[2]))
        print("Verified the 18 original run recipes and ordered, disjoint random manifests.", flush=True)
    elif len(sys.argv) == 4 and sys.argv[1] == "run":
        execute(home, Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("Usage: run_so2sat_terramind_students.py preflight OUTPUT | run OUTPUT TEACHER")


if __name__ == "__main__":
    main()
