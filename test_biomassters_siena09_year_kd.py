import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_biomassters_siena09_year_kd as follower


class YearKDFollowerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.teacher_state = self.root / "year_terramind_followup/state.json"
        self.teacher_state.parent.mkdir()
        self.teacher_state.write_text(json.dumps({"status": "running"}))

    def state(self):
        return json.loads((self.root / "year_kd_followup/state.json").read_text())

    def completed_teacher(self):
        self.teacher_state.write_text(json.dumps({"status": "completed", "verified": True}))

    def test_waits_then_runs_cache_and_six_students_in_order(self):
        def finish_teacher(_):
            self.assertEqual(self.state()["status"], "waiting_for_teacher")
            gpu.assert_not_called()
            self.completed_teacher()

        with patch.object(follower.time, "sleep", side_effect=finish_teacher), \
             patch.object(follower, "wait_for_gpu") as gpu, \
             patch.object(follower.dag, "verify_task_output") as verify, \
             patch.object(follower.dag, "task_command", side_effect=lambda task, root: [task["id"]]), \
             patch.object(follower.subprocess, "run") as execute:
            follower.run(self.root, poll_seconds=0)
        expected = ["cache-year", *(f"train-year-{kind}" for kind in follower.BUDGETS["year"])]
        self.assertEqual(self.state()["status"], "completed")
        self.assertEqual(self.state()["completed"], expected)
        self.assertEqual([call.args[0][0] for call in execute.call_args_list], expected)
        self.assertEqual(gpu.call_count, len(expected))
        self.assertEqual(verify.call_args_list[0].args[0]["id"], "teacher-year-terramind-full")

    def test_failure_does_not_launch_students(self):
        self.completed_teacher()
        with patch.object(follower, "wait_for_gpu"), \
             patch.object(follower.dag, "verify_task_output"), \
             patch.object(follower.dag, "task_command", return_value=["cache"]), \
             patch.object(follower.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "cache")) as execute:
            with self.assertRaises(subprocess.CalledProcessError):
                follower.run(self.root)
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(self.state()["status"], "failed")
        self.assertEqual(self.state()["completed"], [])

    def test_existing_cache_is_never_overwritten(self):
        self.completed_teacher()
        cache = self.root / "kd/year"
        cache.mkdir(parents=True)
        (cache / "existing").write_text("preserve")
        with patch.object(follower, "wait_for_gpu") as gpu, \
             patch.object(follower.dag, "verify_task_output"), \
             patch.object(follower.subprocess, "run") as execute:
            with self.assertRaises(FileExistsError):
                follower.run(self.root)
        gpu.assert_not_called()
        execute.assert_not_called()
        self.assertEqual((cache / "existing").read_text(), "preserve")
        self.assertEqual(self.state()["status"], "failed")

    def test_gpu_probe_waits_until_nearly_all_memory_is_free(self):
        gib = 1024**3
        results = [unittest.mock.Mock(stdout=f"{40 * gib} {48 * gib}"),
                   unittest.mock.Mock(stdout=f"{48 * gib - 512 * 1024**2} {48 * gib}")]
        with patch.object(follower.subprocess, "run", side_effect=results) as probe, \
             patch.object(follower.time, "sleep") as sleep:
            follower.wait_for_gpu(poll_seconds=1)
        self.assertEqual(probe.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_failed_teacher_never_probes_gpu(self):
        self.teacher_state.write_text(json.dumps({"status": "failed"}))
        with patch.object(follower, "wait_for_gpu") as gpu, \
             patch.object(follower.subprocess, "run") as execute:
            with self.assertRaisesRegex(RuntimeError, "teacher failed"):
                follower.run(self.root)
        gpu.assert_not_called()
        execute.assert_not_called()
        self.assertEqual(self.state()["status"], "failed")


if __name__ == "__main__":
    unittest.main()
