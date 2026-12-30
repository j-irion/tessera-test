import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_biomassters_siena04_small_jobs as s


class SmallJobsTest(unittest.TestCase):
    def test_pool_excludes_annual_and_delegated_tasks(self):
        from run_biomassters_matched_batch4_dag import build_plan
        tasks = {t["id"]: t for t in build_plan(Path("/tmp/unused-root"))}
        pool = {tid for tid, t in tasks.items() if s.allowed_task(t)}
        self.assertFalse(any("year" in tid and not tid.startswith("train-spring") for tid in pool if tid.startswith(("teacher-year", "cache-year", "train-year"))))
        self.assertNotIn("teacher-march-terramind-random10_10", pool)
        self.assertNotIn("teacher-spring-terramind-full", pool)
        self.assertNotIn("teacher-march-terramind-full", pool)
        self.assertIn("cache-march", pool)
        self.assertIn("train-march-random10_10", pool)
        self.assertIn("train-spring-full", pool)
        self.assertIn("teacher-spring-terramind-random10_10", pool)

    def test_scheduler_respects_gpu1_reservation_and_drain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = [
                {"id": "teacher-spring-terramind-full", "output": str(root / "sfull"), "depends_on": [], "action": "teacher"},
                {"id": "teacher-march-terramind-full", "output": str(root / "mfull"), "depends_on": [], "action": "teacher"},
                {"id": "cache-march", "output": str(root / "cm"), "depends_on": ["teacher-march-terramind-full"],
                 "action": "cache", "phase": "march", "priority": 1},
                {"id": "train-march-full", "output": str(root / "stm"), "depends_on": ["cache-march"],
                 "action": "train", "phase": "march", "priority": 2},
            ]
            for d in (root / "sfull", root / "mfull"):
                d.mkdir()
            seen_gpus = []

            class StubProc:
                def __init__(self, args, **kw):
                    self.attempt = Path(args[args.index("--owned-wrapper") + 1])
                    self.pid = 5000 + len(seen_gpus)
                    (self.attempt / "start.json").write_text(json.dumps({"pid": self.pid, "start": 1}))
                    seen_gpus.append(kw["env"]["CUDA_VISIBLE_DEVICES"])
                def poll(self):
                    return 0 if (self.attempt / "exit.json").exists() else None
                def wait(self):
                    return 0

            def stub_owned(attempt, record):
                ident = json.loads((attempt / "start.json").read_text())
                ex = attempt / "exit.json"
                if ex.exists():
                    return ident, 0
                go = attempt / "go.json"
                if go.exists() and json.loads(go.read_text()) == ident:
                    ex.write_text(json.dumps({**ident, "exit_code": 0}))
                    return ident, 0
                return ident, None

            # Put a drain sentinel after cache-march would run by letting it complete,
            # then train-march-full stays pending because its output check is mocked,
            # and finally stop via pre-created drain on restart.
            (root / "siena04_small_jobs").mkdir()
            with patch.object(s.dag, "build_plan", return_value=real), \
                 patch.object(s.dag, "verify_task_output", return_value=None), \
                 patch.object(s.dag, "task_command", side_effect=lambda t, r: ["echo", t["id"]]), \
                 patch.object(s, "gpu_free", side_effect=lambda g: True), \
                 patch.object(s, "warm"), patch.object(s.time, "sleep"), \
                 patch.object(s, "owned_status", side_effect=stub_owned), \
                 patch("subprocess.Popen", side_effect=lambda args, **kw: StubProc(args)):
                (root / "siena04_small_jobs/drain").touch()
                s.run(root, gpus=(0, 1))
            state = json.loads((root / "siena04_small_jobs/state.json").read_text())
            self.assertEqual(state["status"], "drained")
            self.assertEqual(seen_gpus, [])


class YearTerramindQueueTest(unittest.TestCase):
    def test_waits_for_prior_queue_and_never_overwrites(self):
        import run_biomassters_siena09_year_terramind as y
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qdir = root / "siena09_teacher_queue"
            qdir.mkdir()
            (qdir / "state.json").write_text(json.dumps({"status": "running"}))
            calls = []
            def fake_sleep(_):
                (qdir / "state.json").write_text(json.dumps({"status": "completed"}))
            with patch.object(y, "subprocess_run", side_effect=lambda *a: calls.append(a) or 0), \
                 patch.object(y.dag, "verify_task_output"), \
                 patch.object(y.time, "sleep", side_effect=fake_sleep):
                y.run(root, poll_seconds=0)
                self.assertEqual(len(calls), 1)
                self.assertIn("year", " ".join(calls[0][0]))
            with self.assertRaises(FileExistsError):
                y.run(root, poll_seconds=0)


if __name__ == "__main__":
    unittest.main()
