import copy
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from verify_so2sat_terramind_matched import verify_config, verify_evaluation

ROOT = Path(__file__).resolve().parent


def evaluation():
    return {
        "model": "convnext_xl",
        "seed": 234,
        "overall_pixel_rmse": 47.0,
        "seasons": {name: {"counts": [1, 2, 3, 4]} for name in ("winter", "spring", "summer", "autumn")},
    }


def configurations():
    candidate = {
        "work_dir": "/new/run",
        "encoder": {"name": "terramind"},
        "dataset": {"budget": 19000},
        "decoder": {"name": "linear"},
        "preprocessing": {"resize": 224},
        "criterion": {"name": "cross_entropy"},
        "optimizer": {"lr": 1e-5},
        "batch_size": 4,
        "task": {"eval_interval": 1},
    }
    original = copy.deepcopy(candidate)
    original["batch_size"] = 8
    baseline = copy.deepcopy(candidate)
    baseline["encoder"] = {"name": "dofa"}
    baseline["work_dir"] = "/old/run"
    return candidate, original, baseline, copy.deepcopy(baseline)


class VerificationTests(unittest.TestCase):
    def test_completed_annual_evaluation(self):
        verify_evaluation(evaluation())
        bad = evaluation()
        del bad["seasons"]["summer"]
        with self.assertRaises(ValueError):
            verify_evaluation(bad)
        bad = evaluation()
        bad["overall_pixel_rmse"] = float("nan")
        with self.assertRaises(ValueError):
            verify_evaluation(bad)

    def test_recipe_matches_both_other_teachers(self):
        candidate, original, dofa, ssl = configurations()
        verify_config(candidate, original, dofa, ssl, Path("/new/run"))
        ssl["optimizer"]["lr"] = 1e-4
        with self.assertRaisesRegex(ValueError, "SSL4EO"):
            verify_config(candidate, original, dofa, ssl, Path("/new/run"))

    def test_original_encoder_and_data_are_preserved(self):
        candidate, original, dofa, ssl = configurations()
        original["dataset"]["budget"] = 2000
        with self.assertRaisesRegex(ValueError, "dataset"):
            verify_config(candidate, original, dofa, ssl, Path("/new/run"))
        candidate, original, dofa, ssl = configurations()
        original["encoder"]["name"] = "other"
        with self.assertRaisesRegex(ValueError, "encoder"):
            verify_config(candidate, original, dofa, ssl, Path("/new/run"))


class QueueGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.repo = self.home / "tessera-test"
        (self.repo / "data/runs").mkdir(parents=True)
        shutil.copy(ROOT / "verify_so2sat_terramind_matched.py", self.repo)
        self.bin = self.home / "bin"
        self.bin.mkdir()
        fake_tmux = self.bin / "tmux"
        fake_tmux.write_text("#!/bin/sh\nif [ ! -e \"$HOME/tmux_seen\" ]; then touch \"$HOME/tmux_seen\"; exit 0; fi\nexit 1\n")
        fake_tmux.chmod(0o755)
        (self.repo / "data/biomassters_year_cnn_siena_01.log").write_text("")
        self.env = {**os.environ, "HOME": str(self.home), "PATH": f"{self.bin}:{os.environ['PATH']}"}
        self.run_dir = self.repo / "data/runs/so2sat_terramind_recipe_matched_01"

    def run_queue(self):
        return subprocess.run(["bash", str(ROOT / "run_so2sat_terramind_matched_queue.sh")], env=self.env, text=True, capture_output=True, timeout=15)

    def test_existing_results_are_not_overwritten(self):
        self.run_dir.mkdir()
        (self.run_dir / "sentinel").write_text("preserve")
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.run_dir / "sentinel").read_text(), "preserve")
        self.assertFalse((self.run_dir / "queue.log").exists())

    def test_waits_while_annual_session_exists(self):
        (self.bin / "tmux").write_text("#!/bin/sh\nif [ ! -e \"$HOME/tmux_seen\" ]; then touch \"$HOME/tmux_seen\"; exit 0; fi\nif [ ! -e \"$HOME/tmux_waited\" ]; then touch \"$HOME/tmux_waited\"; exit 0; fi\nexit 1\n")
        sleeper = self.bin / "sleep"
        sleeper.write_text("#!/bin/sh\nprintf '%s' \"$1\" > \"$HOME/slept\"\n")
        sleeper.chmod(0o755)
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.home / "slept").read_text(), "60")
        self.assertFalse((self.run_dir / "training").exists())

    def test_failure_without_annual_success(self):
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not report successful completion", (self.run_dir / "queue.log").read_text())
        self.assertFalse((self.run_dir / "training").exists())

    def test_refuses_stale_completion_marker(self):
        (self.repo / "data/biomassters_year_cnn_siena_01.log").write_text("Both annual CNN teachers and seasonal evaluations completed.\n")
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already contains a completion marker", (self.run_dir / "queue.log").read_text())
        self.assertFalse((self.run_dir / "training").exists())

    def test_failure_on_incomplete_annual_evaluation(self):
        (self.bin / "tmux").write_text("#!/bin/sh\nif [ ! -e \"$HOME/tmux_seen\" ]; then touch \"$HOME/tmux_seen\"; exit 0; fi\necho 'Both annual CNN teachers and seasonal evaluations completed.' >> \"$HOME/tessera-test/data/biomassters_year_cnn_siena_01.log\"\nexit 1\n")
        directory = self.repo / "data/runs/biomassters_year_cnn_siena_01/evaluation"
        directory.mkdir(parents=True)
        (directory / "convnext_xl.json").write_text(json.dumps({"model": "convnext_xl", "seed": 234}))
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.run_dir / "training").exists())


if __name__ == "__main__":
    unittest.main()
