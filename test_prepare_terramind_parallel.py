import json
import tempfile
import unittest
from pathlib import Path

from prepare_terramind_parallel import latest_records


class ResumeTest(unittest.TestCase):
    def test_latest_status_wins_and_missing_log_is_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            self.assertEqual(latest_records(path), {})
            rows = [{"path": "a", "status": "error"}, {"path": "b", "status": "no_clear_scene"},
                    {"path": "a", "status": "prepared"}]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            found = latest_records(path)
            self.assertEqual(found["a"]["status"], "prepared")
            self.assertEqual(found["b"]["status"], "no_clear_scene")


if __name__ == "__main__":
    unittest.main()
