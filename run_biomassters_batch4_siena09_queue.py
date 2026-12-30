"""Run two isolated siena09 teachers; this does not register or unschedule siena04 work.

Run once with ~/pangaea-bench/.venv/bin/python -u run_biomassters_batch4_siena09_queue.py.
The queue directory is a permanent single-attempt record, including on failure.
"""
import json
from pathlib import Path
import signal
import subprocess
import time

from run_biomassters_matched_batch4_dag import PANGAEA, build_plan, task_command, verify_task_output

ROOT = Path.home() / "tessera-test/data/runs/biomassters_batch4_offload_siena09_01"
INITIAL = "teacher-march-terramind-random10_10"
TEACHERS = ("teacher-year-ssl4eo-full", "teacher-year-resnet50-full")
POLL_SECONDS = 60
GPU_PROBE = (
    "import torch; "
    "assert torch.cuda.is_available(), 'CUDA unavailable'; "
    "free, total = torch.cuda.mem_get_info(0); print(f'{free} {total}')"
)


def wait_for_gpu():
    while True:
        result = subprocess.run(
            ["env", "CUDA_VISIBLE_DEVICES=0", str(PANGAEA / ".venv/bin/python"), "-c", GPU_PROBE],
            capture_output=True, text=True, check=True,
        )
        free, total = map(int, result.stdout.split())
        if free >= 35 * 1024**3 and free * 10 >= total * 9:
            return
        time.sleep(POLL_SECONDS)


def execute(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected existing isolated root: {root}")
    tasks = {task["id"]: task for task in build_plan(root)}
    queue = root / "siena09_teacher_queue"
    queue.mkdir()  # Exclusive creation prevents retries and concurrent queues.
    state = {"status": "waiting", "completed": [], "current": INITIAL,
             "note": "Standalone siena09 only; not registered or unscheduled on siena04."}

    def save():
        temporary = queue / "state.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(queue / "state.json")

    def stop(signum, frame):
        raise InterruptedError(f"Received signal {signum}")

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        save()
        exit_path = root / f"{INITIAL}.exit"
        while not exit_path.exists():
            time.sleep(POLL_SECONDS)
        if exit_path.read_text().strip() != "0":
            raise RuntimeError(f"Initial task failed or invalid exit file: {exit_path}")
        verify_task_output(tasks[INITIAL], root)
        state["completed"].append(INITIAL)
        for task_id in TEACHERS:
            state.update(status="waiting_for_gpu", current=task_id)
            save()
            task = tasks[task_id]
            output = Path(task["output"])
            if output.parent.is_symlink():
                raise ValueError(f"Refusing symlinked output parent: {output.parent}")
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"Refusing existing task output: {output}")
            wait_for_gpu()
            if output.parent.is_symlink() or output.exists() or output.is_symlink():
                raise FileExistsError(f"Refusing existing task output or symlinked parent: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            state["status"] = "running"
            save()
            with (queue / f"{task_id}.log").open("xb") as log:
                subprocess.run(["env", "CUDA_VISIBLE_DEVICES=0", *task_command(task, root)],
                               cwd=PANGAEA, stdout=log, stderr=subprocess.STDOUT, check=True)
            verify_task_output(task, root)
            state["completed"].append(task_id)
            save()
        state.update(status="completed", current=None)
        save()
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        save()
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    execute(ROOT)
