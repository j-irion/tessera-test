import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import run_biomassters_matched_batch4_eval as driver


class DriverTests(unittest.TestCase):
    def args(self, *extra):
        return driver.parse_args(["--kind", "student", "--model", "terramind", "--mode", "spring",
                                  "--budget", "random10", "--checkpoint", "new.pth", "--root", "/project",
                                  "--output", "/output", "--run-root", "/batch4", *extra])

    def test_cli_rejects_mixed_protocols(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit): self.args("--season", "spring")
            with self.assertRaises(SystemExit): self.args("--kind", "teacher", "--model", "supervised")
            with self.assertRaises(SystemExit): self.args("--mode", "annual")
            with self.assertRaises(SystemExit): self.args("--mode", "annual", "--season", "year", "--budget", "random10")
        self.assertEqual(self.args("--mode", "annual", "--season", "winter", "--budget", "full").season, "winter")

    def test_output_is_new_and_does_not_enter_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"; root.mkdir()
            archive = root / "data/runs/old"; archive.mkdir(parents=True)
            with self.assertRaises(ValueError): driver.create_output(root, archive / "new")
            with self.assertRaises(ValueError): driver.create_output(root, root / "results/new")
            with self.assertRaises(ValueError): driver.create_output(root, root / "evaluations")
            driver.create_output(root, root / "evaluations/existing")
            with self.assertRaises(FileExistsError): driver.create_output(root, root / "evaluations/existing")
            driver.create_output(root, root / "evaluations/new/deep")
            self.assertTrue((root / "evaluations/new/deep").is_dir())

    def test_spring_test_view_uses_teacher_or_full_student_statistics_and_checks_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "data/biomassters_3month_01"
            for budget, mean in (("full", 1), ("random10", 2)):
                view = base / budget; view.mkdir(parents=True)
                (view / "ready.json").write_text(json.dumps({"statistics": {"mean": [mean]}}))
                (view / "test_Data_list.csv").write_bytes(b"same")
            paper = root / "data/biomassters_paper_01"; paper.mkdir()
            (paper / "test_Data_list.csv").write_bytes(b"same")
            results = root / "results/biomassters_bin_rmse_01"; results.mkdir(parents=True)
            (results / "results.json").write_text(json.dumps({"bin_counts": [1, 2, 3, 4, 5]}))
            cfgs = []
            def configuration(view, stats):
                cfgs.append((view, stats)); return object()
            dataset = types.SimpleNamespace(id_list=range(2773))
            class Dataset:
                id_list = dataset.id_list
                def __len__(self): return 2773
            modules = {
                "hydra": types.ModuleType("hydra"),
                "hydra.utils": types.SimpleNamespace(instantiate=lambda cfg, split: Dataset()),
                "biomassters_kd": types.SimpleNamespace(PANGAEA=Path("/pangaea")),
                "evaluate_biomassters_three_month_bins": types.SimpleNamespace(configuration=configuration, validate_ready=lambda ready, chips: None),
                "omegaconf": types.SimpleNamespace(OmegaConf=object()),
            }
            with patch.dict("sys.modules", modules):
                args = self.args("--root", str(root))
                self.assertEqual(driver.test_spec(args)[2], [1, 2, 3, 4, 5])
                self.assertEqual(cfgs[-1][1]["mean"], [1])
                args.kind = "teacher"
                driver.test_spec(args)
                self.assertEqual(cfgs[-1][1]["mean"], [2])
                (paper / "test_Data_list.csv").write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "Test split differs"):
                    driver.test_spec(args)

    def test_annual_year_uses_all_season_reference_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); base = root / "data/biomassters_year_seasons_01"
            for name in ("teacher", "students"):
                view = base / name; view.mkdir(parents=True)
                (view / "test_Data_list.csv").write_bytes(b"same")
            for name in ("teacher", "students"):
                (base / name / "ready.json").write_text(json.dumps({"statistics": {"mean": [1], "std": [2]}}))
            paper = root / "data/biomassters_paper_01"; paper.mkdir()
            (paper / "test_Data_list.csv").write_bytes(b"same")
            (base / "teacher/ready.json").write_text(json.dumps({"statistics": {"mean": [1], "std": [2]}}))
            results = root / "results/biomassters_year_seasons_eval_01"; results.mkdir(parents=True)
            (results / "results.json").write_text(json.dumps({"results": {
                f"teacher_{s}": {"raw_five_bin_counts": [i] * 5}
                for i, s in enumerate(driver.SEASONS, 1)}}))
            cfg = types.SimpleNamespace(data_mean=types.SimpleNamespace(), data_std=types.SimpleNamespace())
            class Dataset:
                id_list = range(2773)
                observations = [(i, 0) for i in range(2773)]
                def __len__(self): return len(self.observations)
            modules = {
                "hydra": types.ModuleType("hydra"),
                "hydra.utils": types.SimpleNamespace(instantiate=lambda cfg, split: Dataset()),
                "biomassters_kd": types.SimpleNamespace(PANGAEA=Path("/pangaea")),
                "evaluate_biomassters_three_month_bins": types.SimpleNamespace(configuration=None, validate_ready=None),
                "omegaconf": types.SimpleNamespace(OmegaConf=types.SimpleNamespace(load=lambda path: cfg)),
                "biomassters_year_seasons": types.SimpleNamespace(SEASONS={s: (i,) for i, s in enumerate(driver.SEASONS)}),
            }
            with patch.dict("sys.modules", modules):
                args = self.args("--root", str(root), "--mode", "annual", "--season", "year", "--budget", "full")
                self.assertEqual(driver.test_spec(args)[2], [10] * 5)
                self.assertEqual(cfg.months, list(range(12)))
                args.season = "spring"
                self.assertEqual(driver.test_spec(args)[2], [2] * 5)
                self.assertEqual(cfg.months, [6, 7, 8])
                (base / "teacher/test_Data_list.csv").write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "teacher and student"):
                    driver.test_spec(args)


if __name__ == "__main__": unittest.main()
