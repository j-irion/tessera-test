import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_biomassters_batch4_siena09_queue as queue


class Siena09QueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.exit = self.root / f"{queue.INITIAL}.exit"
        self.calls = []
        self.patches = [
            patch.object(queue, "PANGAEA", self.root),
            patch.object(queue.subprocess, "run", side_effect=self.run_process),
            patch.object(queue, "verify_task_output", side_effect=self.verify),
            patch.object(queue.time, "sleep", side_effect=self.sleep),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.probes = [(1, 100), (36 * 1024**3, 48 * 1024**3), (40 * 1024**3, 40 * 1024**3)]
        self.failure = None
        self.exit_on_sleep = True

    def sleep(self, seconds):
        self.calls.append("sleep")
        if self.exit_on_sleep and not self.exit.exists():
            self.exit.write_text("0\n")

    def run_process(self, command, **kwargs):
        if "-c" in command:
            self.calls.append("gpu")
            free, total = self.probes.pop(0) if len(self.probes) > 1 else self.probes[0]
            return subprocess.CompletedProcess(command, 0, f"{free} {total}", "")
        task = next(t for t in queue.build_plan(self.root) if t["action"] == "teacher" and t["run_root"] == command[-1])
        self.calls.append(task["id"])
        Path(task["output"]).mkdir(parents=True)
        if self.failure == task["id"] + ":process":
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    def verify(self, task, root):
        self.calls.append("verify:" + task["id"])
        if self.failure == task["id"] + ":verify":
            raise ValueError("bad output")

    def state(self):
        return json.loads((self.root / "siena09_teacher_queue/state.json").read_text())

    def test_wait_order_gpu_and_completion(self):
        queue.execute(self.root)
        a, b = queue.TEACHERS
        self.assertEqual(self.calls, ["sleep", "verify:" + queue.INITIAL, "gpu", "sleep", "gpu", "sleep", "gpu", a,
                                      "verify:" + a, "gpu", b, "verify:" + b])
        self.assertEqual(self.state()["completed"], [queue.INITIAL, a, b])
        self.assertEqual(self.state()["status"], "completed")
        self.assertIn("not registered or unscheduled", self.state()["note"])
        with self.assertRaises(FileExistsError):
            queue.execute(self.root)

    def test_initial_exit_failure(self):
        self.exit.write_text("1\n")
        with self.assertRaises(RuntimeError):
            queue.execute(self.root)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.state()["status"], "failed")

    def test_existing_target_stops_before_gpu(self):
        self.exit.write_text("0\n")
        target = next(t for t in queue.build_plan(self.root) if t["id"] == queue.TEACHERS[0])
        Path(target["output"]).mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            queue.execute(self.root)
        self.assertEqual(self.calls, ["verify:" + queue.INITIAL])
        self.assertEqual(self.state()["status"], "failed")

    def test_existing_second_target_stops_after_first(self):
        self.exit.write_text("0")
        target = next(t for t in queue.build_plan(self.root) if t["id"] == queue.TEACHERS[1])
        Path(target["output"]).mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            queue.execute(self.root)
        self.assertIn("verify:" + queue.TEACHERS[0], self.calls)
        self.assertNotIn(queue.TEACHERS[1], self.calls)
        self.assertEqual(self.state()["status"], "failed")

    def test_verification_and_process_failures_stop_queue(self):
        for failure in (queue.INITIAL + ":verify", queue.TEACHERS[0] + ":verify", queue.TEACHERS[0] + ":process"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.exit = self.root / f"{queue.INITIAL}.exit"
                self.exit.write_text("0")
                self.calls.clear()
                self.failure = failure
                with self.assertRaises((ValueError, subprocess.CalledProcessError)):
                    queue.execute(self.root)
                self.assertNotIn(queue.TEACHERS[1], self.calls)
                self.assertEqual(self.state()["status"], "failed")


if __name__ == "__main__":
    unittest.main()
