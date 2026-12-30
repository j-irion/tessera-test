import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify_biomassters_batch4_setup as verify


class VerifyBatch4SetupTests(unittest.TestCase):
    def test_hash_and_ready_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "a.json"
            target.write_text("{}")
            expected = {"a.json": verify.sha256(target)}
            verify.verify_hashes(root, expected)
            target.write_text("changed")
            with self.assertRaises(ValueError):
                verify.verify_hashes(root, expected)
            link = root / "link.json"
            link.symlink_to(target)
            with self.assertRaises(ValueError):
                verify.verify_hashes(root, {"link.json": verify.sha256(target)})
            stats = {"mean": [1] * 11, "std": [1] * 11}
            (root / "ready.json").write_text(json.dumps({"splits": {"train": 1}, "statistics": stats}))
            (root / "train_Data_list.csv").write_text("chip_id\na\n")
            verify.verify_ready(root / "ready.json")
            (root / "train_Data_list.csv").write_text("chip_id\na\nb\n")
            with self.assertRaises(ValueError):
                verify.verify_ready(root / "ready.json")

    def test_environment_rejects_wrong_torch_or_gpu(self):
        fake_torch = type("T", (), {"__version__": "2.14.0+cu130", "version": type("V", (), {"cuda": "13.0"})})
        with patch.object(verify.sys, "version_info", (3, 11, 16)), patch.dict("sys.modules", {"torch": fake_torch, "torchvision": type("V", (), {"__version__": "0.29.0"})}):
            with self.assertRaisesRegex(RuntimeError, "Unexpected torch"):
                verify.verify_environment()


if __name__ == "__main__":
    unittest.main()
