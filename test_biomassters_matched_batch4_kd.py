import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import run_biomassters_matched_batch4_kd as driver


class Config(SimpleNamespace):
    def get(self, name, default=None):
        return getattr(self, name, default)


def dataset_config(target="base"):
    return Config(_target_=target, root_path="unused", multi_temporal=1, temp=6,
                  bands=Config(optical=["B1", "B2"]),
                  data_mean=Config(optical=[1.0, 2.0]), data_std=Config(optical=[3.0, 4.0]))


class MatchedBatch4KDTest(unittest.TestCase):
    def test_exact_task_matrix(self):
        self.assertEqual([len(driver.BUDGETS[p]) for p in ("march", "spring", "year")], [13, 7, 6])
        self.assertEqual(len(set(driver.BUDGETS["march"])), 13)

    def test_manifest_membership_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = path / "random10.json"
            manifest.write_text(json.dumps({"chip_ids": ["b"]}))
            plan = path / "replication_plan.json"
            plan.write_text(json.dumps({"subsets": {"random10": {"manifest_sha256": driver.digest(manifest)}}}))
            self.assertEqual(json.loads(driver.checked_manifest(path, "random10", ["a", "b"]))["chip_ids"], ["b"])
            with self.assertRaises(ValueError):
                driver.checked_manifest(path, "random10", ["a"])
            manifest.write_text(json.dumps({"chip_ids": ["a"]}))
            with self.assertRaises(ValueError):
                driver.checked_manifest(path, "random10", ["a", "b"])

    def test_teacher_contract_rejects_old_or_wrong_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher = root / "march/full/terramind/job"
            (teacher / "configs").mkdir(parents=True)
            checkpoint = teacher / "checkpoint__best.pth"
            checkpoint.write_bytes(b"teacher")
            config = SimpleNamespace(batch_size=4, optimizer=SimpleNamespace(lr=1e-5),
                                     encoder=SimpleNamespace(_target_="TerraMind"),
                                     dataset=SimpleNamespace(root_path=str(root / "data")))
            omega = SimpleNamespace(load=lambda path: config if str(path).endswith("config.yaml") else config.encoder)
            kd = SimpleNamespace(encoder_config_path=lambda name: "encoder.yaml")
            self.assertEqual(driver.teacher_contract(checkpoint, root, "march", root / "data", kd, omega)[0], checkpoint.resolve())
            config.batch_size = 8
            with self.assertRaises(ValueError):
                driver.teacher_contract(checkpoint, root, "march", root / "data", kd, omega)
            with self.assertRaises(ValueError):
                driver.teacher_contract(checkpoint, root, "spring", root / "data", kd, omega)

    def test_teacher_preprocessing_checks_each_relevant_field(self):
        original = dataset_config()
        driver.validate_teacher_preprocessing(original, copy.deepcopy(original))
        for field in ("_target_", "multi_temporal", "temp", "months", "bands", "data_mean", "data_std"):
            with self.subTest(field=field):
                changed = copy.deepcopy(original)
                if field in ("bands", "data_mean", "data_std"):
                    getattr(changed, field).optical[0] = 999
                else:
                    setattr(changed, field, [6] if field == "months" else "different")
                with self.assertRaises(ValueError):
                    driver.validate_teacher_preprocessing(changed, original)

    def test_cache_and_all_training_routes(self):
        # Exercise main, including the actual manifest copies and provenance checks,
        # while replacing only the unavailable GPU/model dependencies.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data, random, runs = base / "data", base / "random", base / "data/runs"
            root = base / "new"
            chips = ["a", "b"]
            target = {"march": "base", "spring": "biomassters_three_month.ThreeMonthBioMassters",
                      "year": "biomassters_year_seasons.AnnualBioMassters"}
            paths = {"march": data / "biomassters_paper_01", "spring": data / "biomassters_3month_01/full",
                     "year": data / "biomassters_year_seasons_01/teacher"}
            for path in (*paths.values(), data / "biomassters_year_seasons_01/students"):
                path.mkdir(parents=True, exist_ok=True)
                (path / "ready.json").write_text(json.dumps({"statistics": {"mean": [1.0, 2.0], "std": [3.0, 4.0]}}))
            checkpoints = {}
            for phase in driver.BUDGETS:
                job = root / phase / "full/terramind/job"
                (job / "configs").mkdir(parents=True)
                checkpoints[phase] = job / "checkpoint__best.pth"
                checkpoints[phase].write_bytes(phase.encode())
                (job / "configs/config.yaml").write_text(phase)
            encoder = Config(_target_="TerraMind")
            mismatch = set()
            def load(path):
                if str(path) == "encoder.yaml": return encoder
                phase = Path(path).read_text()
                ds = dataset_config(target[phase]); ds.root_path = str(paths[phase])
                if phase in mismatch: ds.data_mean.optical[0] = 999
                return Config(batch_size=4, optimizer=Config(lr=1e-5), encoder=encoder, dataset=ds)
            omega = Config(load=load)
            kd = Config(configurations=dataset_config, encoder_config_path=lambda name: "encoder.yaml",
                        ids=lambda raw: chips, hash_ids=lambda values: "ids", hash_annual_observations=lambda raw: "observations",
                        fix_seed=Mock(), SEED=234, cache_teacher=Mock(), train=Mock())
            modules = {"torch": Config(cuda=Config(is_available=lambda: True)),
                       "hydra": Config(), "hydra.utils": Config(instantiate=lambda cfg, split: Config()),
                       "omegaconf": Config(OmegaConf=omega), "biomassters_kd": kd}
            with patch.object(driver, "DATA", data), patch.object(driver, "RANDOM", random), \
                    patch.object(driver, "RUNS", runs), patch.dict("sys.modules", modules), \
                    patch.object(driver, "matched_indices", return_value=[7, 8]) as matched:
                # Explicit expected origins, not derived from source().
                origins = {
                    "march": {budget: random for budget in driver.BUDGETS["march"]},
                    "spring": {"full": runs / "biomassters_3month_01/students", "random10": runs / "biomassters_3month_01/students",
                               "median90": runs / "biomassters_3month_01/students", "random50": random, "random50_02": random,
                               "p75_145": runs / "biomassters_3month_percentile_students_01", "p95_268": runs / "biomassters_3month_percentile_students_01"},
                    "year": {budget: runs / ("biomassters_year_matched_01" if budget == "matched_year" else "biomassters_year_seasons_01/students")
                             for budget in driver.BUDGETS["year"]},
                }
                for phase, entries in origins.items():
                    for budget, origin in entries.items():
                        with self.subTest(phase=phase, budget=budget):
                            self.assertEqual(driver.source(phase, budget), origin)
                            origin.mkdir(parents=True, exist_ok=True)
                            (origin / (budget + ".json")).write_text(json.dumps({"chip_ids": chips}))
                year_source = origins["year"]["matched_year"]
                (year_source / "selection.json").write_text("{}")
                (year_source / "replication_plan.json").write_text(json.dumps({"selection_sha256": driver.digest(year_source / "selection.json")}))
                def invoke(action, phase, kind=None):
                    argv = ["driver", action, "--phase", phase, "--teacher-checkpoint", str(checkpoints[phase]), "--output-root", str(root)]
                    if kind is not None: argv += ["--kind", kind]
                    with patch("sys.argv", argv): driver.main()
                for phase in driver.BUDGETS:
                    mismatch.add(phase)
                    before = kd.cache_teacher.call_count
                    with self.assertRaisesRegex(ValueError, "data_mean"):
                        invoke("cache", phase)
                    self.assertEqual(kd.cache_teacher.call_count, before)
                    self.assertFalse((root / "kd" / phase).exists())
                    mismatch.remove(phase)
                    invoke("cache", phase)
                    call = kd.cache_teacher.call_args
                    self.assertEqual(call.args[0], "terramind")
                    self.assertEqual(call.kwargs, {"three_month": phase == "spring", "annual": phase == "year"})
                    self.assertEqual(kd.RUN, root / "kd" / phase)
                    provenance = json.loads((kd.RUN / "provenance.json").read_text())
                    self.assertEqual(provenance["checkpoint_sha256"], driver.digest(checkpoints[phase]))
                    with self.assertRaises(FileExistsError): invoke("cache", phase)
                    for budget in driver.BUDGETS[phase]:
                        with self.subTest(dispatch=(phase, budget)):
                            invoke("train", phase, budget)
                            call = kd.train.call_args
                            self.assertEqual(call.args[:2], ("terramind", budget))
                            expected = ({"three_month": True} if phase == "spring" else
                                        {"annual": True, "observation_indices": [7, 8], "eval_season": "spring"} if budget == "matched_year" else
                                        {"annual": True} if phase == "year" and budget == "full" else
                                        {"season": budget} if phase == "year" else {})
                            self.assertEqual(call.kwargs, expected)
                self.assertEqual(kd.train.call_count, 26)
                matched.assert_called_once()
                checkpoints["march"].write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "provenance"):
                    invoke("train", "march", "full")
                self.assertEqual(kd.train.call_count, 26)

    def test_matched_selection_detects_changed_observation_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "selection.json").write_text(json.dumps({"indices": [], "training_observation_sha256": "old"}))
            kd = SimpleNamespace(hash_annual_observations=lambda raw: "new")
            with self.assertRaises(ValueError):
                driver.matched_indices(path, [], [], kd)


if __name__ == "__main__":
    unittest.main()
