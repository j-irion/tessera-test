"""Run isolated evaluations only after all batch-4 training tasks finish."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

from run_biomassters_matched_batch4_dag import DEFAULT_ROOT, PROJECT, PANGAEA, SCRIPT_DIR, check_gpus_idle
from run_biomassters_matched_batch4_kd import BUDGETS
from run_biomassters_matched_batch4_eval import FOLDS, SEASONS, TEACHERS


def teacher_subsets(mode):
    if mode == "march":
        return ["original", "full", "random10", "median90", *FOLDS]
    if mode == "spring":
        return ["full", "random10", "median90", *FOLDS]
    return ["full"]


def teacher_directory(run_root, mode, model, budget):
    phase = "year" if mode == "annual" else mode
    subset = model if phase == "year" and model != "terramind" else budget
    return run_root / phase / subset / model


def find_teacher_checkpoint(run_root, mode, model, budget):
    directory = teacher_directory(run_root, mode, model, budget)
    found = list(directory.rglob("checkpoint__best.pth"))
    if len(found) != 1:
        raise ValueError(f"Expected one teacher checkpoint in {directory}, found {len(found)}")
    return found[0]


def regular_jobs(run_root):
    jobs = []

    def add(kind, model, mode, budget, season=None):
        key = f"{kind}-{mode}-{model}-{budget}" + (f"-{season}" if season else "")
        jobs.append(dict(id=key, kind=kind, model=model, mode=mode, budget=budget, season=season))

    for mode in ("march", "spring"):
        for budget in teacher_subsets(mode):
            add("teacher", "terramind", mode, budget)
        for budget in BUDGETS[mode]:
            add("student", "terramind", mode, budget)
    for model in TEACHERS:
        for season in SEASONS:
            add("teacher", model, "annual", "full", season)
    for budget in BUDGETS["year"]:
        for season in SEASONS:
            add("student", "terramind", "annual", budget, season)
    if len({job["id"] for job in jobs}) != len(jobs):
        raise AssertionError("Duplicate regular evaluation id")
    return jobs


def regular_output(run_root, job):
    return run_root / "evaluations" / "regular" / job["id"]


def regular_result_path(run_root, job):
    return regular_output(run_root, job) / "results.json"


def special_jobs(run_root):
    jobs = []
    for mode, scope in (("march", "one_month"), ("spring", "spring")):
        for budget in ("full", "random10"):
            jobs.append(dict(id=f"mc-{mode}-{budget}", kind="mc", mode=mode, scope=scope, budget=budget, model="terramind"))
    jobs.append(dict(id="mc-annual-march", kind="mc", mode="annual_march", scope="annual_march", budget="full", model="terramind"))
    jobs.append(dict(id="mc-annual-year", kind="mc", mode="annual_year", scope="annual_year", budget="full", model="terramind"))
    for budget in ("full", "random10"):
        jobs.append(dict(id=f"residual-teacher-spring-{budget}", kind="teacher_residual", mode="spring", budget=budget, model="terramind"))
    for model in TEACHERS:
        jobs.append(dict(id=f"residual-teacher-annual-{model}", kind="teacher_residual", mode="annual", budget="full", model=model))
    for budget in ("full", "random10"):
        jobs.append(dict(id=f"residual-student-spring-{budget}", kind="student_residual", mode="spring", budget=budget, model="terramind"))
    jobs.append(dict(id="teacher-example-original", kind="teacher_example", model="terramind", mode="march", budget="original"))
    jobs.append(dict(id="feature-area", kind="features", task="area"))
    jobs.append(dict(id="feature-umap", kind="features", task="umap"))
    return jobs


def pooled_four(season_results):
    raw_n = [sum(item["raw_five_bin_counts"][i] for item in season_results) for i in range(5)]
    raw_sse = [sum(item["raw_five_bin_squared_errors"][i] for item in season_results) for i in range(5)]
    from summarize_biomassters_bins import four_bins
    counts, rmse = four_bins(raw_n, raw_sse)
    return {"counts": counts, "bin_rmse": rmse, "pooled_pixel_rmse": math.sqrt(sum(raw_sse) / sum(raw_n)),
            "raw_five_bin_counts": raw_n, "raw_five_bin_squared_errors": raw_sse,
            "seasons": list(SEASONS), "chip_count": season_results[0]["chip_count"]}


def build_pooled_annual(run_root):
    from evaluate_biomassters_subset_bins import read_test_rmse
    summary = {}
    for model in TEACHERS:
        items = []
        for season in SEASONS:
            job = next(j for j in regular_jobs(run_root) if (j["kind"], j["model"], j["mode"], j["season"]) == ("teacher", model, "annual", season))
            items.append(json.loads(regular_result_path(run_root, job).read_text()))
        pooled = pooled_four(items)
        log = teacher_directory(run_root, "annual", model, "full") / "launcher.log"
        saved = read_test_rmse(log.read_text(errors="replace"))
        if abs(pooled["pooled_pixel_rmse"] - saved) > .0011:
            raise ValueError(f"Annual pooled teacher RMSE differs from launcher: {model} {pooled['pooled_pixel_rmse']} vs {saved}")
        pooled["saved_overall_rmse"] = saved
        summary[f"teacher-{model}"] = pooled
    for budget in BUDGETS["year"]:
        items = []
        for season in SEASONS:
            job = next(j for j in regular_jobs(run_root) if (j["kind"], j["budget"], j["mode"], j["season"]) == ("student", budget, "annual", season))
            items.append(json.loads(regular_result_path(run_root, job).read_text()))
        pooled = pooled_four(items)
        phase_dir = run_root / "kd" / "year" / "students" / f"terramind_{budget}"
        info = json.loads((phase_dir / "metrics.json").read_text())
        test_season = "spring" if budget == "matched_year" else budget if budget in SEASONS else "year"
        own = next(item for item, season in zip(items, SEASONS) if season == test_season) if test_season != "year" else pooled
        if abs(own["pooled_pixel_rmse"] - info["test_rmse"]) > .0011:
            raise ValueError(f"Annual student saved test RMSE mismatch: {budget}")
        pooled["saved_test_rmse"] = info["test_rmse"]
        pooled["saved_test_season"] = test_season
        summary[f"student-{budget}"] = pooled
    path = run_root / "evaluations" / "annual_pooled_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def regular_command(run_root, job):
    args = [sys.executable, "-u", str(SCRIPT_DIR / "run_biomassters_matched_batch4_eval.py"),
            "--kind", job["kind"], "--model", job["model"], "--mode", job["mode"], "--budget", job["budget"],
            "--root", str(PROJECT), "--run-root", str(run_root), "--output", str(regular_output(run_root, job))]
    checkpoint = (find_teacher_checkpoint(run_root, job["mode"], job["model"], job["budget"]) if job["kind"] == "teacher"
                  else run_root / "kd" / job["mode"] / "students" / f"terramind_{job['budget']}" / "student_best.pth")
    args += ["--checkpoint", str(checkpoint)]
    if job["season"]:
        args += ["--season", job["season"]]
    return args


def run_pool(jobs, gpus, root, log_dir, command_for):
    log_dir.mkdir(parents=True, exist_ok=False)
    work = queue.Queue()
    for job in jobs:
        work.put(job)
    lock = threading.Lock()
    failures = []
    stop = threading.Event()
    base_env = os.environ.copy()
    base_env.update({"PYTHONPATH": f"{PANGAEA}:{PROJECT}" + (":" + base_env["PYTHONPATH"] if base_env.get("PYTHONPATH") else ""),
                     "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"})

    def worker(gpu):
        while not stop.is_set():
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            start = __import__("time").monotonic()
            log_path = log_dir / f"{job['id']}.log"
            with log_path.open("xb") as handle:
                result = subprocess.run(command_for(job), stdout=handle, stderr=subprocess.STDOUT,
                                        cwd=str(PANGAEA), env=dict(base_env, CUDA_VISIBLE_DEVICES=str(gpu)))
            with lock:
                with (root / "evaluations" / f"stage_{log_dir.name}.log").open("a") as stage_log:
                    stage_log.write(f"{job['id']} gpu={gpu} exit={result.returncode} seconds={__import__('time').monotonic()-start:.1f}\n")
                if result.returncode != 0:
                    failures.append((job["id"], result.returncode))
                    stop.set()
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise RuntimeError(f"Evaluation tasks failed: {failures}")


def eval_args_for(job, run_root, season_override=None):
    import run_biomassters_matched_batch4_eval as ev
    mode = "annual" if job["mode"] == "annual_year" or job["mode"] == "annual_march" else job["mode"]
    season = season_override
    if mode == "annual" and season is None:
        season = "year"
    budget = "full" if job["budget"] == "full" or mode == "annual" else job["budget"]
    checkpoint = (find_teacher_checkpoint(run_root, mode, job["model"], budget) if job.get("kind") != "student_residual"
                  else run_root / "kd" / mode / "students" / f"terramind_{job['budget']}" / "student_best.pth")
    argv = ["--kind", "student" if job.get("kind") == "student_residual" else "teacher", "--model", job["model"],
            "--mode", mode, "--budget", budget, "--checkpoint", str(checkpoint), "--root", str(PROJECT),
            "--run-root", str(run_root), "--output", str(run_root / "evaluations" / "special" / job["id"])]
    if mode == "annual":
        argv += ["--season", season]
    return ev.parse_args(argv)


def teacher_spec(run_root, job):
    from hydra.utils import instantiate
    import run_biomassters_matched_batch4_eval as ev
    import biomassters_kd as kd
    from omegaconf import OmegaConf
    if job["mode"] == "annual_march":
        args = eval_args_for(job, run_root, season_override="year")
        ev.validate_teacher(args, OmegaConf, kd)
        cfg, _, _ = ev.test_spec(args)
        cfg.months = [6]
        dataset = instantiate(cfg, split="test")
        if len(dataset) != 2773 or len(dataset.id_list) != 2773:
            raise ValueError("Annual-normalized March test view differs")
        reference_job = next(j for j in regular_jobs(run_root) if (j["kind"], j["mode"], j["budget"]) == ("teacher", "march", "full"))
        counts = json.loads(regular_result_path(run_root, reference_job).read_text())["counts"]
        expected_rmse = None
        run_dir = teacher_directory(run_root, "year", "terramind", "full")
        return cfg, dataset, run_dir, counts, expected_rmse
    mode = job["mode"]
    season = "year" if mode == "annual" else None
    args = eval_args_for(job, run_root, season_override=season)
    ev.validate_teacher(args, OmegaConf, kd)
    cfg, dataset, _ = ev.test_spec(args)
    run_dir = teacher_directory(run_root, mode, job["model"], args.budget)
    if mode == "annual":
        pooled = json.loads((run_root / "evaluations/annual_pooled_summary.json").read_text())[f"teacher-{job['model']}"]
        counts, expected_rmse = pooled["counts"], pooled["pooled_pixel_rmse"]
    else:
        budget = args.budget
        reg = next(j for j in regular_jobs(run_root) if (j["kind"], j["mode"], j["budget"], j["season"]) == ("teacher", mode, budget, None))
        saved = json.loads(regular_result_path(run_root, reg).read_text())
        counts, expected_rmse = saved["counts"], saved["pooled_pixel_rmse"]
    return cfg, dataset, run_dir, counts, expected_rmse


def run_student_residual(run_root, job):
    import numpy as np
    import torch
    import run_biomassters_matched_batch4_eval as ev
    from biomassters_kd import DATA, SEED, View, loader, preprocessor, student_bands
    from evaluate_biomassters_teacher_residuals import batch_statistics, sample_offsets, sample_ranks
    from biomassters_teacher_residuals_common import LABELS

    args = eval_args_for(job, run_root)
    info = ev.validate_student(args)
    checkpoint = Path(args.checkpoint)
    regular = next(j for j in regular_jobs(run_root) if (j["kind"], j["mode"], j["budget"], j["season"]) == ("student", "spring", job["budget"], None))
    saved = json.loads(regular_result_path(run_root, regular).read_text())
    if ev.sha256(checkpoint) != saved["checkpoint_sha256"]:
        raise ValueError("Student checkpoint differs from evaluated checkpoint")
    cfg, dataset, _ = ev.test_spec(args)
    kd_fix = __import__("biomassters_kd").fix_seed
    kd_fix(SEED)
    model, bands, input_size, epoch = ev.load_model(args, cfg)
    model = model.cuda().eval()
    data = loader(View(dataset, preprocessor(cfg, bands, input_size), list(range(len(dataset)))), 8)
    expected_counts = [int(x) for x in saved["counts"]]
    ranks = sample_ranks(expected_counts)
    totals = torch.zeros((5, 4), dtype=torch.float64, device="cuda")
    seen = np.zeros(4, dtype=np.int64)
    truths, residuals = [[] for _ in LABELS], [[] for _ in LABELS]
    with torch.inference_mode():
        for image, target, _ in data:
            image = image.cuda(non_blocking=True); target = target.cuda(non_blocking=True)
            _, err, bins, count, values = batch_statistics(model(image), target)
            totals += values
            for i, batch_count in enumerate(count.cpu().tolist()):
                offsets = sample_offsets(ranks[i], int(seen[i]), int(batch_count))
                if len(offsets):
                    locations = torch.nonzero(bins == i, as_tuple=False).flatten()
                    chosen = locations[torch.as_tensor(offsets, device="cuda", dtype=torch.long)]
                    ref = target.reshape(-1)
                    truths[i].append(ref[chosen].cpu().numpy())
                    residuals[i].append(err[chosen].float().cpu().numpy())
                seen[i] += batch_count
    counts, signed, squared, over, under = totals.cpu().numpy()
    if [int(v) for v in counts] != expected_counts or seen.tolist() != expected_counts:
        raise ValueError("Student residual pixel counts differ")
    overall = math.sqrt(float(squared.sum() / counts.sum()))
    if abs(overall - saved["pooled_pixel_rmse"]) > .0011 or abs(overall - info["test_rmse"]) > .0011:
        raise ValueError("Student residual RMSE differs from saved evaluation")
    samples, bins_out = {}, []
    for i, label in enumerate(LABELS):
        truth = np.concatenate(truths[i]); residual = np.concatenate(residuals[i])
        n = int(counts[i])
        samples[f"truth_{i}"] = truth; samples[f"residual_{i}"] = residual
        bins_out.append({"bin": label, "count": n, "mean_residual": float(signed[i] / n),
                         "over_count": int(over[i]), "under_count": int(under[i]), "equal_count": int(n - over[i] - under[i]),
                         "sample_size": len(truth), "sample_residual_quantiles_05_25_50_75_95": [float(x) for x in np.quantile(residual, [.05, .25, .5, .75, .95])]})
    dest = run_root / "evaluations" / "special" / job["id"]
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "terramind.npz").open("xb") as f:
        np.savez_compressed(f, **samples)
    result = {"scope": "spring", "student": "terramind", "training_budget": job["budget"], "seed": SEED,
              "residual_definition": "prediction minus reference, Mg/ha", "overall_rmse": overall, "saved_overall_rmse": saved["pooled_pixel_rmse"],
              "checkpoint": str(checkpoint.resolve()), "checkpoint_epoch": epoch, "inference_batch_size": 8,
              "sample_per_bin_max": 12000, "bins": bins_out}
    with (dest / "terramind.json").open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")


def execute_special(run_root, task_id):
    if not (run_root / "TRAINING_COMPLETE").is_file() or not (run_root / "evaluations/annual_pooled_summary.json").is_file():
        raise RuntimeError("Training or regular evaluation summaries are incomplete")
    jobs = {job["id"]: job for job in special_jobs(run_root)}
    if task_id not in jobs:
        raise ValueError(f"Unknown special task: {task_id}")
    job = jobs[task_id]
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if job["kind"] == "student_residual":
        run_student_residual(run_root, job)
        return
    if job["kind"] == "teacher_example":
        checkpoint = find_teacher_checkpoint(run_root, "march", "terramind", "original")
        output = run_root / "evaluations" / "special" / job["id"]
        subprocess.run([sys.executable, "-u", str(SCRIPT_DIR / "plot_biomassters_teacher_example.py"),
                        "--checkpoint", str(checkpoint), "--output", str(output)], check=True, cwd=str(PANGAEA))
        if not (output / "metadata.json").is_file():
            raise RuntimeError("Teacher example metadata missing")
        return
    if job["kind"] == "features":
        from run_biomassters_matched_batch4_features import run_area, run_umap
        (run_area if job["task"] == "area" else run_umap)(run_root)
        expected = (run_root / "evaluations/special/area_plots/metrics.json" if job["task"] == "area"
                    else run_root / "evaluations/special/finetuned_umap/metadata.json")
        if not expected.is_file():
            raise RuntimeError(f"Feature analysis output missing: {expected}")
        return
    spec = teacher_spec(run_root, job)
    if job["kind"] == "mc":
        from evaluate_biomassters_spring_mc_dropout import run
        dest_root = run_root / "evaluations" / "special" / job["id"]
        run(job["model"], job["budget"], scope=job["scope"], spec=spec, output_root=dest_root, min_free_gib=12)
        expected = dest_root / job["budget"] / f"{job['model']}.json"
    else:
        from evaluate_biomassters_teacher_residuals import evaluate_teacher
        output_root = run_root / "evaluations" / "special" / job["id"]
        scope = "annual" if job["mode"] == "annual" else "spring"
        evaluate_teacher(scope, job["model"], job["budget"], spec=spec, output_root=output_root, min_free_gib=12)
        expected = output_root / scope / job["budget"] / f"{job['model']}.json"
    if not expected.is_file():
        raise RuntimeError(f"Expected evaluation output was not written: {expected}")


def start_cpu_jobs(run_root):
    import time
    checkpoint = find_teacher_checkpoint(run_root, "annual", "terramind", "full")
    cpu_root = run_root / "evaluations" / "cpu"
    logs = run_root / "evaluations" / "logs_cpu"
    logs.mkdir()
    cpu_root.mkdir()
    env = dict(os.environ, PYTHONPATH=f"{PANGAEA}:{PROJECT}", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="6", MKL_NUM_THREADS="6")
    specs = [("monthly_pilot", "evaluate_biomassters_monthly_pilot.py"), ("season_umap", "plot_biomassters_season_umap.py")]
    running = []
    for name, script in specs:
        handle = (logs / f"{name}.log").open("xb")
        proc = subprocess.Popen([sys.executable, "-u", str(SCRIPT_DIR / script), "--checkpoint", str(checkpoint),
                                 "--output", str(cpu_root / name)], stdout=handle, stderr=subprocess.STDOUT,
                                cwd=str(PANGAEA), env=env, start_new_session=True)
        running.append((name, proc, handle))
    return running


def finish_cpu_jobs(running, timeout=6 * 3600):
    import time
    deadline = time.monotonic() + timeout
    for name, proc, handle in running:
        try:
            remaining = deadline - time.monotonic()
            code = proc.wait(timeout=max(1, remaining))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"CPU analysis timed out: {name}") from exc
        finally:
            handle.close()
        if code != 0:
            raise RuntimeError(f"CPU analysis failed: {name}, exit {code}")


def terminate_cpu_jobs(running):
    import signal
    for _, proc, handle in running:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        handle.close()


def run_cpu_postplots(run_root):
    import shutil
    cpu_root = run_root / "evaluations" / "cpu"
    pilot = cpu_root / "monthly_pilot"
    season_umap = cpu_root / "season_umap"
    if not (pilot / "completed.json").is_file() or not (season_umap / "umap.npy").is_file():
        raise RuntimeError("CPU TerraMind analysis outputs are incomplete")
    results_path = cpu_root / "season_results.json"
    results = {"results": {}}
    for season in SEASONS:
        job = next(j for j in regular_jobs(run_root) if (j["kind"], j["model"], j["mode"], j["season"]) == ("teacher", "terramind", "annual", season))
        results["results"][f"teacher_{season}"] = json.loads(regular_result_path(run_root, job).read_text())
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    manifest_dir = cpu_root / "season_umap_manifest"
    manifest_dir.mkdir()
    manifest_copy = manifest_dir / "observations.json"
    shutil.copy2(season_umap / "observations.json", manifest_copy)
    env = dict(os.environ, PYTHONPATH=f"{PANGAEA}:{PROJECT}", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="6")
    commands = [
        [sys.executable, "-u", str(SCRIPT_DIR / "plot_biomassters_monthly_alternatives.py"), "--source", str(pilot),
         "--output", str(run_root / "evaluations/derived/monthly_alternatives")],
        [sys.executable, "-u", str(SCRIPT_DIR / "plot_biomassters_season_differences.py"), "--results", str(results_path),
         "--features", str(season_umap / "features.npz"), "--observations", str(manifest_copy),
         "--output", str(run_root / "evaluations/derived/season_differences")],
    ]
    logs = run_root / "evaluations" / "logs_cpu_post"
    logs.mkdir()
    for index, command in enumerate(commands):
        with (logs / f"post_{index}.log").open("xb") as handle:
            subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, cwd=str(PANGAEA), env=env, check=True)


def run_all(run_root, gpus):
    evaluations = run_root / "evaluations"
    if evaluations.exists() or evaluations.is_symlink():
        raise FileExistsError(f"Refusing existing evaluation root: {evaluations}")
    summary = json.loads((run_root / "summary.json").read_text())
    if not (run_root / "TRAINING_COMPLETE").is_file() or summary["failed"] is not None or len(summary["completed"]) != 59:
        raise RuntimeError("All 59 training/cache tasks must complete successfully before evaluation")
    check_gpus_idle(gpus)
    evaluations.mkdir()
    running_cpu = []
    try:
        running_cpu = start_cpu_jobs(run_root)
        run_pool(regular_jobs(run_root), gpus, run_root, evaluations / "logs_regular", lambda job: regular_command(run_root, job))
        build_pooled_annual(run_root)
        finish_cpu_jobs(running_cpu)
        run_cpu_postplots(run_root)
        special = special_jobs(run_root)
        run_pool(special, gpus, run_root, evaluations / "logs_special",
                 lambda job: [sys.executable, "-u", str(Path(__file__).resolve()), "--run-root", str(run_root), "--special-task", job["id"]])
        (run_root / "EVALUATIONS_COMPLETE").write_text("ok\n")
    except BaseException:
        terminate_cpu_jobs(running_cpu)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--special-task")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gpus", default="0,1")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps({"regular": len(regular_jobs(args.run_root)), "special": special_jobs(args.run_root),
                          "regular_jobs": regular_jobs(args.run_root)}, indent=2))
    elif args.special_task:
        execute_special(args.run_root, args.special_task)
    else:
        run_all(args.run_root, [int(value) for value in args.gpus.split(",") if value != ""])


if __name__ == "__main__":
    main()
