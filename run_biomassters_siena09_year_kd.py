"""Wait for the siena09 annual TerraMind teacher, then cache and train six KD students.

Single attempt: an existing journal or output blocks a new launch. A failed or
interrupted attempt must be inspected manually; this script never resumes it.
"""
import json
import os
from pathlib import Path
import subprocess
import time

import run_biomassters_matched_batch4_dag as dag
from run_biomassters_batch4_siena09_queue import GPU_PROBE
from run_biomassters_matched_batch4_kd import BUDGETS

ROOT = Path.home() / "tessera-test/data/runs/biomassters_batch4_offload_siena09_01"


def wait_for_gpu(poll_seconds=60):
    while True:
        result = subprocess.run(
            ["env", "CUDA_VISIBLE_DEVICES=0", str(dag.PANGAEA / ".venv/bin/python"), "-c", GPU_PROBE],
            capture_output=True, text=True, check=True,
        )
        free, total = map(int, result.stdout.split())
        if free >= 35 * 1024**3 and total - free <= 1024**3:
            return
        time.sleep(poll_seconds)


def run(root=ROOT, poll_seconds=60):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected existing isolated run root: {root}")
    journal = root / "year_kd_followup"
    journal.mkdir()  # A permanent, exclusive attempt marker; never resume automatically.
    state_path = journal / "state.json"
    state = {"status": "waiting_for_teacher", "current": None, "completed": []}

    def save():
        temporary = journal / "state.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)

    try:
        save()
        teacher_state = root / "year_terramind_followup/state.json"
        while True:
            try:
                info = json.loads(teacher_state.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(poll_seconds)
                continue
            if info.get("status") == "completed" and info.get("verified") is True:
                break
            if info.get("status") == "failed":
                raise RuntimeError(f"Annual teacher failed: {info}")
            time.sleep(poll_seconds)

        tasks = {task["id"]: task for task in dag.build_plan(root)}
        dag.verify_task_output(tasks["teacher-year-terramind-full"], root)
        task_ids = ["cache-year", *(f"train-year-{kind}" for kind in BUDGETS["year"])]
        env = os.environ.copy()
        env.update(
            PATH=f"{dag.PANGAEA / '.venv/bin'}:{env.get('PATH', '')}",
            PYTHONPATH=f"{dag.PANGAEA}:{dag.PROJECT}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""),
            OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0",
        )
        for task_id in task_ids:
            task = tasks[task_id]
            output = Path(task["output"])
            if output.exists() or output.is_symlink() or (root / "kd").is_symlink():
                raise FileExistsError(f"Refusing existing output or symlink: {output}")
            state.update(status="waiting_for_gpu", current=task_id)
            save()
            wait_for_gpu()  # Only called after teacher completion; never probes during training.
            if output.exists() or output.is_symlink() or (root / "kd").is_symlink():
                raise FileExistsError(f"Output appeared while waiting: {output}")
            state["status"] = "running"
            save()
            with (journal / f"{task_id}.log").open("xb") as log:
                subprocess.run(dag.task_command(task, root), cwd=dag.PANGAEA, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            dag.verify_task_output(task, root)
            state["completed"].append(task_id)
            save()
        state.update(status="completed", current=None)
        save()
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        save()
        raise


if __name__ == "__main__":
    run()
