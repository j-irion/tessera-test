import os
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent / "run_biomassters_teachers.sh"


class AnnualTeacherLauncherTest(unittest.TestCase):
    def run_model(self, argument, weight, expected, activate=True, custom_run_root=False):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp); p = home / "pangaea-bench"; d = home / "tessera-test/data/biomassters_year_seasons_01/teacher"
            (p / ".venv/bin").mkdir(parents=True); (p / "pretrained_models").mkdir(); (p / "pretrained_models" / weight).touch()
            (home / "tessera-test/data/runs/biomassters_year_teachers_hpc_01").mkdir(parents=True)
            (home / "tessera-test/data/runs/biomassters_year_teachers_hpc_batch8_01").mkdir(parents=True)
            (home / "tessera-test/data/runs/biomassters_year_seasons_01").mkdir(parents=True)
            d.mkdir(parents=True); (d / "ready.json").write_text("{}")
            for split in ("train", "val", "test"): (d / f"{split}_Data_list.csv").write_text("chip_id\nexample\n")
            if activate: (p / ".venv/bin/activate").write_text('export PATH="$PWD/.venv/bin:$PATH"\n')
            (p / "env.sh").write_text("# test environment\n")
            fake_python = p / ".venv/bin/python"
            fake_python.write_text('#!/usr/bin/env bash\nif [[ "$1" == "-" ]]; then echo "[1]"; echo "[1]"; else echo "SMOKE $*"; fi\n')
            fake_python.chmod(0o755)
            fake_torchrun = p / ".venv/bin/torchrun"
            fake_torchrun.write_text('#!/usr/bin/env bash\nprintf "ARG:%s\\n" "$@"\n')
            fake_torchrun.chmod(0o755)
            env = dict(os.environ, HOME=str(home), PANGAEA_DIST_BACKEND="gloo")
            if custom_run_root:
                target = home / "tessera-test/data/runs/custom-annual"; target.mkdir()
                env["BIO_YEAR_BATCH8_ROOT"] = str(target)
            result = subprocess.run(["bash", str(SCRIPT), *argument], env=env, text=True, capture_output=True, check=True)
            self.assertIn(f"=== Fine-tuning {expected}:", result.stdout)
            self.assertIn("ARG:dataset._target_=biomassters_year_seasons.AnnualBioMassters", result.stdout)
            self.assertEqual(result.stdout.count("=== Fine-tuning "), 1)
            self.assertIn(f"SMOKE -u {home}/tessera-test/smoke_biomassters_teachers.py {expected} --real", result.stdout)
            self.assertIn("--year", result.stdout)
            if "--year-batch8" in argument:
                self.assertIn("ARG:batch_size=8", result.stdout)
                self.assertIn("--batch-size 8", result.stdout)
                self.assertIn("ARG:optimizer.lr=1e-5", result.stdout)
                if custom_run_root: self.assertIn(f"ARG:work_dir={target}/{expected}/{expected}", result.stdout)

    def test_selects_annual_ssl4eo_and_dofa_without_requiring_other_weights(self):
        self.run_model(["--year-model", "ssl4eo"], "B13_vitl16_mae_ep99.pth", "ssl4eo")
        self.run_model(["--year-model", "dofa"], "DOFA_ViT_large_e100.pth", "dofa", activate=False)

    def test_annual_batch8_uses_requested_teacher_and_learning_rate(self):
        self.run_model(["--year-batch8", "ssl4eo"], "B13_vitl16_mae_ep99.pth", "ssl4eo")
        self.run_model(["--year-batch8", "dofa"], "DOFA_ViT_large_e100.pth", "dofa", custom_run_root=True)

    def test_original_annual_terramind_mode_is_preserved(self):
        self.run_model(["--year"], "TerraMind_v1_large.pt", "terramind")

    def test_annual_cnn_trains_one_requested_rgb_model_at_batch8(self):
        for model, weight in (("resnet50", "resnet50_a1.safetensors"), ("convnext_xl", "convnext_xlarge.safetensors")):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp); p = home / "pangaea-bench"
                (p / ".venv/bin").mkdir(parents=True); (p / "env.sh").write_text("# test environment\n")
                d = home / "tessera-test/data/biomassters_year_seasons_01/teacher"
                d.mkdir(parents=True); (d / "ready.json").write_text("{}")
                for split in ("train", "val", "test"): (d / f"{split}_Data_list.csv").write_text("chip_id\nexample\n")
                w = home / "tessera-test/data/pretrained_cnn_01"; w.mkdir(); (w / weight).touch()
                target = home / "tessera-test/data/runs/custom-year-cnn"; target.mkdir(parents=True)
                py = p / ".venv/bin/python"; py.write_text('#!/usr/bin/env bash\nif [[ "$1" == "-" ]]; then echo "[1]"; echo "[1]"; else echo "SMOKE $*"; fi\n'); py.chmod(0o755)
                runner = p / ".venv/bin/torchrun"; runner.write_text('#!/usr/bin/env bash\nprintf "ARG:%s\\n" "$@"\n'); runner.chmod(0o755)
                result = subprocess.run(["bash", str(SCRIPT), "--year-cnn", model], env=dict(os.environ, HOME=str(home), BIO_YEAR_CNN_ROOT=str(target)), text=True, capture_output=True, check=True)
                self.assertEqual(result.stdout.count("=== Fine-tuning "), 1)
                self.assertIn(f"=== Fine-tuning {model}: batch=8 learning_rate=1e-5", result.stdout)
                self.assertIn("ARG:dataset._target_=biomassters_year_seasons.AnnualBioMassters", result.stdout)
                self.assertIn("ARG:encoder.input_bands={optical:[B4,B3,B2]}", result.stdout)
                self.assertIn("ARG:batch_size=8", result.stdout); self.assertIn("--year --batch-size 8", result.stdout)
                self.assertIn("ARG:seed=234", result.stdout)
                self.assertIn(f"ARG:work_dir={target}/{model}/{model}", result.stdout)
                self.assertIn(f"ARG:hydra.searchpath=[file://{home}/tessera-test/configs]", result.stdout)

    def test_spring_cnn_trains_one_requested_rgb_model(self):
        for model, weight in (("resnet50", "resnet50_a1.safetensors"), ("convnext_xl", "convnext_xlarge.safetensors")):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp); p = home / "pangaea-bench"
                (p / ".venv/bin").mkdir(parents=True); (p / "env.sh").write_text("# test environment\n")
                d = home / "tessera-test/data/biomassters_3month_01/random10"
                d.mkdir(parents=True); (d / "ready.json").write_text("{}")
                for split in ("train", "val", "test"): (d / f"{split}_Data_list.csv").write_text("chip_id\nexample\n")
                w = home / "tessera-test/data/pretrained_cnn_01"; w.mkdir(); (w / weight).touch()
                (home / "tessera-test/data/runs/biomassters_spring_cnn_01/teachers/random10").mkdir(parents=True)
                py = p / ".venv/bin/python"; py.write_text('#!/usr/bin/env bash\nif [[ "$1" == "-" ]]; then echo "[1]"; echo "[1]"; else echo "SMOKE $*"; fi\n'); py.chmod(0o755)
                runner = p / ".venv/bin/torchrun"; runner.write_text('#!/usr/bin/env bash\nprintf "ARG:%s\\n" "$@"\n'); runner.chmod(0o755)
                result = subprocess.run(["bash", str(SCRIPT), "--spring-cnn", model, "random10"], env=dict(os.environ, HOME=str(home)), text=True, capture_output=True, check=True)
                self.assertEqual(result.stdout.count("=== Fine-tuning "), 1)
                self.assertIn(f"=== Fine-tuning {model}:", result.stdout)
                self.assertIn("ARG:dataset._target_=biomassters_three_month.ThreeMonthBioMassters", result.stdout)
                self.assertIn("ARG:encoder.input_bands={optical:[B4,B3,B2]}", result.stdout)
                self.assertIn("ARG:seed=234", result.stdout)
                self.assertIn(f"ARG:hydra.searchpath=[file://{home}/tessera-test/configs]", result.stdout)

    def test_other_fold_trains_only_ssl4eo_and_dofa(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp); p = home / "pangaea-bench"
            (p / ".venv/bin").mkdir(parents=True); (p / "pretrained_models").mkdir()
            for name in ("B13_vitl16_mae_ep99.pth", "DOFA_ViT_large_e100.pth"): (p / "pretrained_models" / name).touch()
            d = home / "tessera-test/data/biomassters_terramind_folds_01/three_month/random10_02"
            d.mkdir(parents=True); (d / "ready.json").write_text("{}")
            for split in ("train", "val", "test"): (d / f"{split}_Data_list.csv").write_text("chip_id\nexample\n")
            (home / "tessera-test/data/runs/biomassters_other_teachers_folds_01/teachers/three_month").mkdir(parents=True)
            (p / "env.sh").write_text("# test environment\n")
            py = p / ".venv/bin/python"; py.write_text('#!/usr/bin/env bash\nif [[ "$1" == "-" ]]; then echo "[1]"; echo "[1]"; else echo "SMOKE $*"; fi\n'); py.chmod(0o755)
            runner = p / ".venv/bin/torchrun"; runner.write_text('#!/usr/bin/env bash\nprintf "ARG:%s\\n" "$@"\n'); runner.chmod(0o755)
            result = subprocess.run(["bash", str(SCRIPT), "--other-fold", "three_month", "random10_02"], env=dict(os.environ, HOME=str(home)), text=True, capture_output=True, check=True)
            self.assertEqual(result.stdout.count("=== Fine-tuning "), 2)
            self.assertIn("=== Fine-tuning ssl4eo:", result.stdout); self.assertIn("=== Fine-tuning dofa:", result.stdout)
            self.assertNotIn("=== Fine-tuning terramind:", result.stdout)
            self.assertEqual(result.stdout.count("ARG:dataset._target_=biomassters_three_month.ThreeMonthBioMassters"), 2)
            self.assertEqual(result.stdout.count("ARG:seed=234"), 2)


if __name__ == "__main__": unittest.main()
