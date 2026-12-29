import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_so2sat_terramind_students as pipeline

ROOT = Path(__file__).resolve().parent
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(home, output):
    specs = pipeline.student_runs(home, output)
    full = list(range(19000))
    nested = home / "data/geobench/manifests/mSo2Sat_nested_seed234.json"
    write_json(nested, {"budget_indices": {"19000": full}})
    write_json(specs[0].manifest, {"indices": full})
    for spec in specs[2:14]:
        count = spec.budget
        fold = int(spec.name[-2:])
        indices = full[fold * count:(fold + 1) * count]
        write_json(spec.manifest, {"indices": indices})
        if fold == 0:
            fraction = "50pct" if count == 9500 else "10pct"
            write_json(home / f"data/geobench/manifests/kd_replicate_folds_seed234/{fraction}-fold00.json", {"indices": indices})
    old_teacher = home / "pangaea-runs/so2sat-terramind-large-nested-n19000/20260916_154634_b7bc23_terramind_large_mso2sat_cls_linear_so2sat_scaling/checkpoint__best.pth"
    for spec in specs:
        old_manifest = spec.manifest
        if spec.name.startswith("guided/"):
            old_manifest = spec.reference.parent / "old_manifest.json"
            write_json(old_manifest, {"indices": full[:spec.budget]})
        meta = {"teacher_checkpoint": str(old_teacher), "teacher_encoder": "terramind_large_mso2sat",
                "train_indices_manifest": str(old_manifest), "budget": spec.budget, "seed": 234,
                "student": "mobilenetv3_large_075", "student_input_bands": BANDS, "epochs": 50,
                "batch_size": 8, "optimizer": "AdamW", "learning_rate": 1e-4,
                "learning_rate_schedule": "pangaea_multistep", "temperature": 8, "hard_label_weight": spec.alpha}
        write_json(spec.reference, meta)
        (spec.reference.parent / "launcher.log").write_text("using cached teacher logits:" if spec.warm_cache else "caching teacher logits:")
    return specs


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.output = self.home / "new"
        self.output.mkdir()
        self.specs = fixture(self.home, self.output)

    def test_exact_run_count_budgets_and_shared_cache(self):
        specs, full = pipeline.check_references(self.home, self.output)
        self.assertEqual(len(specs), 18)
        self.assertEqual(len(full), 19000)
        self.assertEqual([s.budget for s in specs], [19000, 19000] + [9500] * 2 + [1900] * 10 + [1904] * 2 + [9497] * 2)
        self.assertEqual(specs[0].cache_name, specs[1].cache_name)
        self.assertFalse(specs[0].warm_cache)
        self.assertTrue(specs[1].warm_cache)
        self.assertEqual(len({s.cache_name for s in specs}), 17)

    def test_reference_recipe_and_cache_state_must_match(self):
        spec = self.specs[4]
        meta = json.loads(spec.reference.read_text())
        meta["temperature"] = 1
        write_json(spec.reference, meta)
        with self.assertRaisesRegex(ValueError, "temperature"):
            pipeline.check_references(self.home, self.output)
        meta["temperature"] = 8
        write_json(spec.reference, meta)
        (spec.reference.parent / "launcher.log").write_text("using cached teacher logits:")
        with self.assertRaisesRegex(ValueError, "cache behavior"):
            pipeline.check_references(self.home, self.output)

    def test_duplicate_or_changed_random_subset_rejected(self):
        spec = self.specs[5]
        write_json(spec.manifest, {"indices": list(range(1900))})
        with self.assertRaisesRegex(ValueError, "partition"):
            pipeline.check_references(self.home, self.output)

    def test_fold_zero_order_is_preserved(self):
        p = self.home / "data/geobench/manifests/kd_replicate_folds_seed234/10pct-fold00.json"
        indices = json.loads(p.read_text())["indices"]
        write_json(p, {"indices": indices[::-1]})
        with self.assertRaisesRegex(ValueError, "orders differ"):
            pipeline.check_references(self.home, self.output)

    def test_new_metrics_must_use_new_teacher_and_manifest(self):
        spec = self.specs[0]
        teacher = self.home / "new_teacher.pth"
        meta = json.loads(spec.reference.read_text())
        meta["teacher_checkpoint"] = str(teacher.resolve())
        meta["train_indices_manifest"] = str(spec.manifest.resolve())
        meta["test"] = {"accuracy": 0.6}
        self.assertEqual(pipeline.validate_metrics(spec, meta, teacher), 0.6)
        meta["teacher_checkpoint"] = "/old/teacher.pth"
        with self.assertRaisesRegex(ValueError, "teacher_checkpoint"):
            pipeline.validate_metrics(spec, meta, teacher)

    def test_student_command_and_cold_cache(self):
        spec = self.specs[0]
        teacher = self.home / "teacher.pth"
        teacher.write_text("checkpoint")
        (self.output / "teacher-logits").mkdir()
        commands = []
        def fake_run(command, log):
            commands.append(command)
            log.write_text("caching teacher logits:")
            destination = Path(command[command.index("--output-dir") + 1])
            cache = Path(command[command.index("--teacher-logit-cache") + 1])
            cache.write_text("logits")
            meta = json.loads(spec.reference.read_text())
            meta["teacher_checkpoint"] = str(teacher.resolve())
            meta["train_indices_manifest"] = str(spec.manifest.resolve())
            meta["test"] = {"accuracy": 0.6}
            write_json(destination / "metrics.json", meta)
            write_json(destination / "history.json", [{"epoch": i} for i in range(1, 51)])
            (destination / "student_best.pth").write_text("best")
        with patch.object(pipeline, "wait_for_gpu"), patch.object(pipeline, "check_environment"), patch.object(pipeline, "run_logged", side_effect=fake_run):
            score = pipeline.run_student(spec, teacher, self.output, pipeline.file_identity(teacher), set(range(19000)))
        self.assertEqual(score, 0.6)
        command = commands[0]
        self.assertEqual(command[command.index("--temperature") + 1], "8")
        self.assertEqual(command[command.index("--workers") + 1], "4")
        self.assertNotIn("--initialization-seed", command)
        self.assertTrue((self.output / "teacher-logits/full.pt").exists())
        with patch.object(pipeline, "wait_for_gpu"), patch.object(pipeline, "check_environment"), self.assertRaisesRegex(ValueError, "cache state"):
            pipeline.run_student(spec, teacher, self.output, pipeline.file_identity(teacher), set(range(19000)))

    def test_execution_order_and_summary(self):
        teacher = self.home / "teacher.pth"
        teacher.write_text("checkpoint")
        events = []
        def student(spec, *args):
            events.append(spec.name)
            return 0.5
        def log(command, path):
            events.append(command[2])
        with patch.object(pipeline, "sha256", return_value="digest"), patch.object(pipeline, "run_student", side_effect=student), \
             patch.object(pipeline, "wait_for_gpu"), patch.object(pipeline, "check_environment"), patch.object(pipeline, "run_logged", side_effect=log):
            pipeline.execute(self.home, self.output, teacher)
        self.assertEqual(events[:14], [s.name for s in self.specs[:14]])
        self.assertEqual(events[14], "selection")
        self.assertEqual(events[15:19], [s.name for s in self.specs[14:]])
        self.assertEqual(events[19], "representation")
        summary = json.loads((self.output / "student_summary.json").read_text())
        self.assertEqual(summary["random_10pct"], {"n": 10, "mean_accuracy": 0.5, "sample_sd": 0.0})
        self.assertEqual(summary["random_50pct"]["n"], 2)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.root = self.home / "tessera-test"
        (self.root / "data/runs/so2sat_terramind_recipe_matched_01").mkdir(parents=True)
        (self.root / "data/runs/so2sat_terramind_recipe_matched_01/queue.log").write_text("waiting\n")
        self.bin = self.home / "bin"
        self.bin.mkdir()
        tmux = self.bin / "tmux"
        tmux.write_text("#!/bin/sh\nif [ ! -e \"$HOME/seen\" ]; then touch \"$HOME/seen\"; exit 0; fi\nexit 1\n")
        tmux.chmod(0o755)
        for name in ("python3", "sha256sum"):
            path = self.bin / name
            path.write_text("#!/bin/sh\nexit 0\n")
            path.chmod(0o755)
        self.env = {**os.environ, "HOME": str(self.home), "PATH": f"{self.bin}:{os.environ['PATH']}"}
        self.output = self.root / "data/runs/so2sat_terramind_students_matched_01"

    def run_queue(self):
        return subprocess.run(["bash", str(ROOT / "run_so2sat_terramind_students_queue.sh")], env=self.env, text=True, capture_output=True, timeout=15)

    def test_teacher_failure_prevents_students(self):
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not report successful completion", (self.output / "queue.log").read_text())
        self.assertFalse((self.output / "students").exists())

    def test_stale_teacher_marker_is_rejected(self):
        (self.root / "data/runs/so2sat_terramind_recipe_matched_01/queue.log").write_text("Matched TerraMind teacher and test evaluation completed at yesterday\n")
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already contains a completion marker", (self.output / "queue.log").read_text())

    def test_existing_output_is_not_overwritten(self):
        self.output.mkdir()
        (self.output / "sentinel").write_text("preserve")
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.output / "sentinel").read_text(), "preserve")

    def test_waits_until_teacher_session_exits(self):
        (self.bin / "tmux").write_text("#!/bin/sh\nif [ ! -e \"$HOME/seen\" ]; then touch \"$HOME/seen\"; exit 0; fi\nif [ ! -e \"$HOME/waited\" ]; then touch \"$HOME/waited\"; exit 0; fi\nexit 1\n")
        sleep = self.bin / "sleep"
        sleep.write_text("#!/bin/sh\nprintf '%s' \"$1\" > \"$HOME/slept\"\n")
        sleep.chmod(0o755)
        result = self.run_queue()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.home / "slept").read_text(), "60")
        self.assertFalse((self.output / "students").exists())


if __name__ == "__main__":
    unittest.main()
