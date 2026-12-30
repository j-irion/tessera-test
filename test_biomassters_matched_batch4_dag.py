from pathlib import Path
import unittest

from run_biomassters_matched_batch4_dag import build_plan, preserve_partial_outputs, task_command


class Batch4DAGTests(unittest.TestCase):
    def test_counts_and_dependencies(self):
        root = Path("/new/batch4")
        tasks = build_plan(root)
        self.assertEqual(len(tasks), 59)
        self.assertEqual(sum(t["action"] == "teacher" for t in tasks), 30)
        self.assertEqual(sum(t["action"] == "cache" for t in tasks), 3)
        self.assertEqual(sum(t["action"] == "train" for t in tasks), 26)
        by_id = {t["id"]: t for t in tasks}
        for phase, count in (("march", 13), ("spring", 7), ("year", 6)):
            train = [t for t in tasks if t["action"] == "train" and t["phase"] == phase]
            self.assertEqual(len(train), count)
            for task in train:
                self.assertEqual(task["depends_on"], [f"cache-{phase}"])
            self.assertEqual(by_id[f"cache-{phase}"]["depends_on"], [f"teacher-{phase}-terramind-full"])

    def test_partial_preservation_keeps_completed_and_dependencies_valid(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = dict(id="a", action="teacher", output=str(root / "a"), depends_on=[])
            cache = dict(id="b", action="cache", output=str(root / "b"), depends_on=["a"])
            train = dict(id="c", action="train", output=str(root / "c"), depends_on=["b"])
            tasks = [full, cache, train]
            (root / "a").mkdir(); (root / "b").mkdir()
            moved = preserve_partial_outputs(root, tasks, ["a"])
            self.assertTrue((root / "a").is_dir())
            self.assertFalse((root / "b").exists())
            self.assertEqual(len(moved), 1)
            with self.assertRaises(ValueError):
                preserve_partial_outputs(root, tasks, ["c"])

    def test_teacher_cli_contract(self):
        task = next(t for t in build_plan(Path("/new")) if t["id"] == "teacher-year-dofa-full")
        cmd = task_command(task, Path("/new"))
        self.assertEqual(cmd[-5:], ["--batch4", "dofa", "year", "full", "/new/year/dofa"])


if __name__ == "__main__":
    unittest.main()
