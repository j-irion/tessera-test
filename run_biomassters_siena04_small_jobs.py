"""Run only small March/spring batch-4 tasks on siena04 after the live handover.

Never touches the spring full-data teacher already running on GPU 1, the stopped
original coordinator, or annual tasks. GPU 0 is available once annual TerraMind is
stopped; GPU 1 is used only after spring full is verified and its GPU is idle.

Drain safely: touch <run_root>/siena04_small_jobs/drain or send SIGINT/SIGTERM to
this controller only. To resume after drain, remove `drain` and rerun the command.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import run_biomassters_matched_batch4_dag as dag
from run_biomassters_batch4_siena04_handover import atomic_json, owned_status

DEFAULT_ROOT = Path.home() / "tessera-test/data/runs/biomassters_matched_batch4_01"
DELEGATED_TO_SIENA09 = {
    "teacher-march-terramind-random10_10",
    "teacher-year-terramind-full",
    "teacher-year-ssl4eo-full",
    "teacher-year-resnet50-full",
}


def allowed_task(task):
    """Only small March/spring caches, KD students and subset teachers."""
    tid = task["id"]
    if tid in DELEGATED_TO_SIENA09 or tid.startswith("year"):
        return False
    if task["action"] == "train":
        return task["phase"] == "march" or task["phase"] == "spring"
    if task["action"] == "cache":
        return task["phase"] in ("march", "spring")
    return (task.get("model") == "terramind" and task.get("mode") in ("one_month", "three_month")
            and task.get("subset") != "full")


def spring_finished(tasks, root, running_pids):
    """Spring full counts as complete only after its worker exited and output verifies."""
    if tasks["teacher-spring-terramind-full"]["id"] in running_pids:
        return False
    out = Path(tasks["teacher-spring-terramind-full"]["output"])
    if not out.exists() or list(out.rglob("checkpoint__best.pth")) == []:
        return False
    try:
        dag.verify_task_output(tasks["teacher-spring-terramind-full"], root)
    except Exception:
        return False
    return True


def gpu_free(gpu):
    used = int(subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
    return used < 1024


def warm(gpu, env):
    dag.warm_gpu(dict(env, CUDA_VISIBLE_DEVICES=str(gpu)))


def run(root, gpus=(0, 1)):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected existing run root: {root}")
    all_tasks = {t["id"]: t for t in dag.build_plan(root)}
    tasks = {tid: t for tid, t in all_tasks.items() if allowed_task(t)}
    directory = root / "siena04_small_jobs"
    directory.mkdir(exist_ok=True)
    if directory.is_symlink():
        raise ValueError("Small-jobs state directory must not be a symlink")
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = directory / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {
            "completed": [], "owned": {}, "failed": {}, "status": "running"}
        done = set(state["completed"])
        for tid in list(done):
            if tid not in tasks:
                raise RuntimeError(f"Journal contains unexpected task: {tid}")
            dag.verify_task_output(tasks[tid], root)
        env = os.environ.copy()
        env.update(PATH=str(dag.PANGAEA / ".venv/bin") + ":" + env.get("PATH", ""),
                   PYTHONPATH=f"{dag.PANGAEA}:{dag.PROJECT}" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        draining = False
        def stop(signum, frame):
            nonlocal draining
            draining = True
        handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
        running = {}  # gpu -> {task, attempt, record, process?}
        try:
            # Reconcile previously launched owned wrappers via durable exit markers.
            for gpu_s, record in list(state["owned"].items()):
                gpu = int(gpu_s)
                attempt = directory / record["attempt"]
                identity, code = owned_status(attempt, record)
                if code is None:
                    running[gpu] = {"task": tasks[record["id"]], "attempt": attempt, "record": record}
                else:
                    finish_task(gpu, running, state, state_path, tasks, done, root, code, draining=True)

            while True:
                draining = draining or (directory / "drain").exists()
                # Completed spring full teacher (run by the paused original DAG) unlocks cache-spring.
                live_adopted = set()
                # Keep marker of known full completion in done for dependency checks only.
                march_full = "teacher-march-terramind-full"
                if march_full not in done and dag.verify_task_output(all_tasks[march_full], root) is None:
                    done.add(march_full)
                if spring_finished(all_tasks, root, {v["task"]["id"] for v in running.values()}):
                    done.add("teacher-spring-terramind-full")

                for gpu, item in list(running.items()):
                    code = owned_status(item["attempt"], item["record"])[1]
                    if code is not None:
                        finish_task(gpu, running, state, state_path, tasks, done, root, code, draining)

                if not draining:
                    running_ids = {i["task"]["id"] for i in running.values()}
                    ready = [t for tid, t in tasks.items()
                             if tid not in done and tid not in state["failed"] and tid not in running_ids
                             and not Path(t["output"]).exists() and not Path(t["output"]).is_symlink()
                             and (set(t["depends_on"]) - {"teacher-spring-terramind-full", "teacher-march-terramind-full"}) <= done
                             and ("teacher-spring-terramind-full" not in t["depends_on"] or "teacher-spring-terramind-full" in done)
                             and ("teacher-march-terramind-full" not in t["depends_on"] or "teacher-march-terramind-full" in done)]
                    # Prefer caches/students and March subset teachers; larger subsets later.
                    def priority(t):
                        return (0 if t["action"] != "teacher" else 1, t["priority"], t["id"])
                    ready.sort(key=priority)
                    for gpu in gpus:
                        if gpu in running or not ready or draining or (directory / "drain").exists():
                            continue
                        # GPU 1 stays reserved for the adopted spring full teacher while it runs.
                        if gpu == 1 and "teacher-spring-terramind-full" not in done:
                            continue
                        if not gpu_free(gpu):
                            continue
                        task = ready.pop(0)
                        out = Path(task["output"])
                        if out.exists() or out.is_symlink():
                            continue
                        if task["action"] == "teacher":
                            out.parent.mkdir(parents=True, exist_ok=True)
                        attempt = directory / f"attempt-{uuid.uuid4().hex}"
                        attempt.mkdir()
                        record = {"id": task["id"], "attempt": attempt.name}
                        state["owned"][str(gpu)] = record
                        atomic_json(state_path, state)
                        log = (attempt / "worker.log").open("xb")
                        child = subprocess.Popen(
                            [sys.executable, str(Path(dag.SCRIPT_DIR) / "run_biomassters_batch4_siena04_handover.py"),
                             "--owned-wrapper", str(attempt), json.dumps(dag.task_command(task, root))],
                            stdout=log, stderr=subprocess.STDOUT, cwd=str(dag.PANGAEA),
                            env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), start_new_session=True)
                        item = {"task": task, "attempt": attempt, "record": record, "process": child, "log": log}
                        running[gpu] = item
                        while not (attempt / "start.json").exists():
                            if child.poll() is not None:
                                raise RuntimeError(f"Wrapper exited before start marker: {task['id']}")
                            time.sleep(0.1)
                        identity, code = owned_status(attempt, record)
                        record["identity"] = identity
                        atomic_json(state_path, state)
                        if draining or (directory / "drain").exists():
                            draining = True
                            (attempt / "cancel").touch(exist_ok=True)
                        else:
                            warm(gpu, env)
                            atomic_json(attempt / "go.json", identity)
                        time.sleep(5)
                if not running:
                    break
                time.sleep(3)
            pending = [tid for tid in tasks if tid not in done and tid not in state["failed"]]
            state.update(status="drained" if draining else "blocked" if pending else "finished", remaining=pending)
            atomic_json(state_path, state)
        finally:
            for item in running.values():
                if 'log' in item:
                    item['log'].close()
            for s, h in handlers.items():
                signal.signal(s, h)


def finish_task(gpu, running, state, state_path, tasks, done, root, code, draining):
    item = running.pop(gpu)
    tid = item["task"]["id"]
    ok = code == 0
    if ok:
        try:
            dag.verify_task_output(item["task"], root)
        except Exception as exc:
            code = -1
            state["failed"][tid] = repr(exc)
            ok = False
    if ok:
        done.add(tid)
        if tid not in state["completed"]:
            state["completed"].append(tid)
    else:
        state["failed"][tid] = f"exit_code={code}"
    state["owned"].pop(str(gpu), None)
    if "process" in item:
        item["process"].wait()
    if "log" in item:
        item["log"].close()
    atomic_json(state_path, state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--gpus", default="0,1")
    args = p.parse_args()
    run(args.root, tuple(int(x) for x in args.gpus.split(",") if x))


if __name__ == "__main__":
    main()
