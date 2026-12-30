"""Run the 30 batch-4 teachers and 26 dependent TerraMind KD students on selected GPUs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_biomassters_matched_batch4_kd import BUDGETS

PROJECT = Path.home() / "tessera-test"
PANGAEA = Path.home() / "pangaea-bench"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = PROJECT / "data/runs/biomassters_matched_batch4_01"


def build_plan(root):
    tasks = []

    def add(task_id, action, output, deps=(), priority=10, **extra):
        tasks.append(dict(id=task_id, action=action, output=str(output), depends_on=list(deps),
                          priority=priority, **extra))

    phases = (("march", "one_month"), ("spring", "three_month"), ("year", "year"))
    for phase, mode in phases:
        teacher_id = f"teacher-{phase}-terramind-full"
        output = root / phase / "full"
        add(teacher_id, "teacher", output, priority=0, model="terramind", mode=mode, subset="full",
            run_root=str(output))
        cache_id = f"cache-{phase}"
        add(cache_id, "cache", root / "kd" / phase, [teacher_id], priority=1, phase=phase)
        for kind in BUDGETS[phase]:
            add(f"train-{phase}-{kind}", "train",
                root / "kd" / phase / "students" / f"terramind_{kind}", [cache_id], priority=2,
                phase=phase, kind=kind)

    for phase, mode in (("march", "one_month"), ("spring", "three_month")):
        subsets = (("original",) if phase == "march" else ()) + ("median90", "random10") + tuple(
            f"random10_{i:02}" for i in range(2, 11))
        for subset in subsets:
            output = root / phase / subset
            add(f"teacher-{phase}-terramind-{subset}", "teacher", output, model="terramind", mode=mode,
                subset=subset, run_root=str(output), priority=10)

    for model in ("ssl4eo", "dofa", "resnet50", "convnext_xl"):
        output = root / "year" / model
        add(f"teacher-year-{model}-full", "teacher", output, model=model, mode="year", subset="full",
            run_root=str(output), priority=5)

    ids = {task["id"] for task in tasks}
    if len(ids) != len(tasks):
        raise AssertionError("Duplicate task identifiers")
    for task in tasks:
        if not set(task["depends_on"]) <= ids:
            raise AssertionError(f"Unknown dependency in {task['id']}")
    return sorted(tasks, key=lambda task: task["id"])


def task_command(task, root):
    if task["action"] == "teacher":
        return ["bash", str(SCRIPT_DIR / "run_biomassters_teachers.sh"), "--batch4", task["model"],
                task["mode"], task["subset"], task["run_root"]]
    phase = task["phase"]
    checkpoint_dir = root / phase / "full"
    checkpoints = list(checkpoint_dir.rglob("checkpoint__best.pth"))
    if len(checkpoints) != 1:
        raise ValueError(f"Expected one teacher checkpoint for {phase}")
    args = [sys.executable, "-u", str(SCRIPT_DIR / "run_biomassters_matched_batch4_kd.py"), task["action"],
            "--phase", phase, "--teacher-checkpoint", str(checkpoints[0]), "--output-root", str(root)]
    if task["action"] == "train":
        args += ["--kind", task["kind"]]
    return args


def verify_task_output(task, root):
    output = Path(task["output"])
    if not output.is_dir() or output.is_symlink():
        raise ValueError(f"Missing task output directory: {output}")
    if task["action"] == "teacher":
        checkpoints = list(output.rglob("checkpoint__best.pth"))
        if len(checkpoints) != 1 or not (checkpoints[0].parent / "configs/config.yaml").is_file():
            raise ValueError(f"Missing unique best teacher checkpoint in {output}")
        from omegaconf import OmegaConf
        from evaluate_biomassters_subset_bins import read_test_rmse
        config = OmegaConf.load(checkpoints[0].parent / "configs/config.yaml")
        if config.batch_size != 4 or float(config.optimizer.lr) != 1e-5:
            raise ValueError(f"Completed teacher has wrong recipe: {config.batch_size} {config.optimizer.lr}")
        log_path = output / task["model"] / "launcher.log"
        if not log_path.is_file():
            raise ValueError(f"Missing launcher log: {log_path}")
        read_test_rmse(log_path.read_text(errors="replace"))
    elif task["action"] == "cache":
        for rel in ("provenance.json", "manifest_hashes.json", "cache/terramind.npy", "cache/terramind.json"):
            if not (output / rel).is_file():
                raise ValueError(f"Missing cache artifact: {output / rel}")
    else:
        for name in ("student_best.pth", "history.json", "metrics.json"):
            if not (output / name).is_file():
                raise ValueError(f"Missing student artifact: {output / name}")


def plan_digest(tasks):
    canonical = [{key: task[key] for key in ("id", "action", "output", "depends_on")} for task in tasks]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def check_gpus_idle(gpus):
    for gpu in gpus:
        used = int(subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).strip())
        if used > 1024:
            raise RuntimeError(f"GPU {gpu} already uses {used} MiB; refusing to share it at queue start")


def terminate_running(running):
    for item in running.values():
        try:
            os.killpg(item["process"].pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 30
    while running and time.monotonic() < deadline:
        for gpu in list(running):
            if running[gpu]["process"].poll() is not None:
                running[gpu]["log"].close()
                del running[gpu]
        if running:
            time.sleep(0.5)
    for item in running.values():
        try:
            os.killpg(item["process"].pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        item["log"].close()


def warm_gpu(env):
    code = "import torch; torch.cuda.init(); assert torch.ones(1, device='cuda').sum().item() == 1"
    last = None
    for _ in range(3):
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            return
        last = result.stderr.strip()[-1000:]
        time.sleep(15)
    raise RuntimeError(f"GPU initialization check failed three times: {last}")


def preserve_partial_outputs(root, tasks, completed):
    done = set(completed)
    known = {task["id"] for task in tasks}
    if not done <= known or any(not set(task["depends_on"]) <= done for task in tasks if task["id"] in done):
        raise ValueError("Completed task set violates DAG dependencies")
    moved = []
    archive = root / "preserved_failed_attempts"
    for task in tasks:
        output = Path(task["output"])
        if task["id"] not in done and (output.exists() or output.is_symlink()):
            archive.mkdir(exist_ok=True)
            destination = archive / f"{task['id']}.{int(time.time())}.{len(moved)}"
            os.replace(output, destination)
            moved.append(str(destination))
    return moved


def execute(root, gpus, preflight=True, resume=False):
    if not resume and (root.exists() or root.is_symlink()):
        raise FileExistsError(f"Refusing existing run root: {root}")
    if resume and (not root.is_dir() or root.is_symlink()):
        raise FileNotFoundError(f"Cannot resume missing run root: {root}")
    if not gpus or len(set(gpus)) != len(gpus) or any(g < 0 for g in gpus):
        raise ValueError("GPUs must be distinct non-negative indices")
    tasks = build_plan(root)
    env_base = os.environ.copy()
    env_base["PATH"] = str(PANGAEA / ".venv/bin") + ":" + env_base.get("PATH", "")
    env_base["PYTHONPATH"] = str(PANGAEA) + ":" + str(PROJECT) + (":" + env_base["PYTHONPATH"] if env_base.get("PYTHONPATH") else "")
    env_base["OMP_NUM_THREADS"] = "4"
    env_base["MKL_NUM_THREADS"] = "4"
    env_base["PYTHONUNBUFFERED"] = "1"
    if preflight:
        subprocess.run([sys.executable, "-u", str(SCRIPT_DIR / "verify_biomassters_batch4_setup.py")], env=env_base, check=True)
        check_gpus_idle(gpus)

    if not resume:
        root.parent.mkdir(parents=True, exist_ok=True)
        root.mkdir()
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            state = json.loads((root / "summary.json").read_text())
            if state["root"] != str(root) or state["plan_sha256"] != plan_digest(tasks):
                raise ValueError("Existing queue plan or root differs; refusing resume")
            for task_id in state["completed"]:
                verify_task_output(next(task for task in tasks if task["id"] == task_id), root)
            preserve_partial_outputs(root, tasks, state["completed"])
            state.update({"gpus": gpus, "failed": None})
            save_json(root / "summary.json", state)
        else:
            (root / "logs").mkdir()
            state = {"version": 1, "root": str(root), "plan_sha256": plan_digest(tasks), "gpus": gpus,
                     "completed": [], "failed": None, "started_at_unix": time.time()}
            save_json(root / "summary.json", state)
        running = {}
        stopping = False

        def stop_handler(signum, frame):
            nonlocal stopping
            stopping = True

        old_handlers = {sig: signal.signal(sig, stop_handler) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            with (root / "queue.log").open("a", buffering=1) as queue_log:
                while len(state["completed"]) < len(tasks):
                    for gpu in list(running):
                        item = running[gpu]
                        code = item["process"].poll()
                        if code is None:
                            continue
                        task = item["task"]
                        duration = time.monotonic() - item["start"]
                        item["log"].close()
                        del running[gpu]
                        if code != 0 or stopping:
                            state["failed"] = {"task": task["id"], "exit_code": code, "gpu": gpu}
                            save_json(root / "summary.json", state)
                            queue_log.write(f"ERROR {task['id']} gpu={gpu} exit={code} duration={duration:.1f}s\n")
                            raise RuntimeError(f"Task {task['id']} failed with exit code {code}")
                        verify_task_output(task, root)
                        state["completed"].append(task["id"])
                        state["failed"] = None
                        save_json(root / "summary.json", state)
                        queue_log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} END {task['id']} gpu={gpu} duration={duration:.1f}s completed={len(state['completed'])}/{len(tasks)}\n")
                    if stopping:
                        raise KeyboardInterrupt("Queue received termination signal")
                    done = set(state["completed"])
                    running_ids = {item["task"]["id"] for item in running.values()}
                    ready = [task for task in tasks if task["id"] not in done and task["id"] not in running_ids
                             and set(task["depends_on"]) <= done]
                    ready.sort(key=lambda task: (task["priority"], task["id"]))
                    for gpu in gpus:
                        if gpu in running or not ready:
                            continue
                        task = ready.pop(0)
                        out = Path(task["output"])
                        if out.exists() or out.is_symlink():
                            raise FileExistsError(f"Task output already exists: {out}")
                        if task["action"] == "teacher":
                            out.parent.mkdir(parents=True, exist_ok=True)
                        env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu))
                        # Never initialize two fresh CUDA contexts simultaneously on this driver.
                        warm_gpu(env)
                        attempt = len(list((root / "logs").glob(task["id"] + ".*.log"))) + 1
                        log = (root / "logs" / f"{task['id']}.{attempt}.log").open("xb")
                        try:
                            proc = subprocess.Popen(task_command(task, root), stdout=log, stderr=subprocess.STDOUT,
                                                    cwd=str(PANGAEA), env=env, start_new_session=True)
                        except BaseException:
                            log.close()
                            raise
                        running[gpu] = {"task": task, "process": proc, "log": log, "start": time.monotonic()}
                        queue_log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} START {task['id']} gpu={gpu} pid={proc.pid}\n")
                        time.sleep(60)
                    time.sleep(2)
            state["finished_at_unix"] = time.time()
            save_json(root / "summary.json", state)
            (root / "TRAINING_COMPLETE").write_text("ok\n")
        except BaseException as exc:
            state["failed"] = state["failed"] or {"error": repr(exc)}
            save_json(root / "summary.json", state)
            terminate_running(running)
            raise
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--resume", action="store_true", help="Explicitly continue a failed/interrupted queue after preserving partial task outputs")
    parser.add_argument("--gpus", default="0,1", help="Comma-separated physical GPU indices (default: 0,1)")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    if not args.output_root.is_absolute():
        parser.error("--output-root must be absolute")
    if args.plan:
        print(json.dumps(build_plan(args.output_root), indent=2))
    else:
        execute(args.output_root, [int(value) for value in args.gpus.split(",") if value != ""], resume=args.resume)


if __name__ == "__main__":
    main()
