"""Queue annual batch-4 TerraMind full teacher on siena09 after its current queue.

Waits until biomassters_batch4_offload_siena09_01/siena09_teacher_queue/state.json
reports status == 'completed' (so the GPU is never shared), then trains and verifies
teacher-year-terramind-full with the standard batch-4 recipe.
"""
import json
from pathlib import Path
import time

import run_biomassters_matched_batch4_dag as dag

ROOT = Path.home() / "tessera-test/data/runs/biomassters_batch4_offload_siena09_01"
TASK_ID = "teacher-year-terramind-full"


def run(root=ROOT, poll_seconds=60):
    queue_state = root / "siena09_teacher_queue/state.json"
    marker = root / "year_terramind_followup"
    marker.mkdir(exist_ok=False)
    while True:
        info = json.loads(queue_state.read_text())
        if info["status"] == "completed":
            break
        if info["status"] == "failed":
            raise RuntimeError(f"Earlier siena09 queue failed; not starting annual TerraMind: {info}")
        time.sleep(poll_seconds)

    tasks = {t["id"]: t for t in dag.build_plan(root)}
    task = tasks[TASK_ID]
    out = Path(task["output"])
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = marker / "state.json"
    state = {"status": "running", "task": TASK_ID}
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    with (marker / "launcher.log").open("xb") as log:
        code = subprocess_run(dag.task_command(task, root), dag.PANGAEA, log)
    if code != 0:
        state.update(status="failed", exit_code=code)
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        raise RuntimeError(f"Annual TerraMind failed with exit code {code}")
    dag.verify_task_output(task, root)
    state.update(status="completed", verified=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n")


def subprocess_run(command, cwd, log):
    import subprocess
    return subprocess.run(command, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT).returncode


if __name__ == "__main__":
    run()
