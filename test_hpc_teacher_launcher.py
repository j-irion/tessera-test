import os
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent / "run_biomassters_teachers.sh"


class AnnualTeacherLauncherTest(unittest.TestCase):
    def run_model(self, argument, weight, expected, activate=True):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp); p = home / "pangaea-bench"; d = home / "tessera-test/data/biomassters_year_seasons_01/teacher"
            (p / ".venv/bin").mkdir(parents=True); (p / "pretrained_models").mkdir(); (p / "pretrained_models" / weight).touch()
            (home / "tessera-test/data/runs/biomassters_year_teachers_hpc_01").mkdir(parents=True)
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
            result = subprocess.run(["bash", str(SCRIPT), *argument], env=env, text=True, capture_output=True, check=True)
            self.assertIn(f"=== Fine-tuning {expected}:", result.stdout)
            self.assertIn("ARG:dataset._target_=biomassters_year_seasons.AnnualBioMassters", result.stdout)
            self.assertEqual(result.stdout.count("=== Fine-tuning "), 1)
            self.assertIn(f"SMOKE -u {home}/tessera-test/smoke_biomassters_teachers.py {expected} --real", result.stdout)
            self.assertIn("--year", result.stdout)

    def test_selects_annual_ssl4eo_and_dofa_without_requiring_other_weights(self):
        self.run_model(["--year-model", "ssl4eo"], "B13_vitl16_mae_ep99.pth", "ssl4eo")
        self.run_model(["--year-model", "dofa"], "DOFA_ViT_large_e100.pth", "dofa", activate=False)

    def test_original_annual_terramind_mode_is_preserved(self):
        self.run_model(["--year"], "TerraMind_v1_large.pt", "terramind")


if __name__ == "__main__": unittest.main()
