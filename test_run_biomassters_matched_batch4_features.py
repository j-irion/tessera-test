from pathlib import Path
import tempfile
import unittest

from run_biomassters_matched_batch4_features import terra_checkpoint


class FeatureRerunTests(unittest.TestCase):
    def test_unique_checkpoint_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "march/original/terramind/job"
            folder.mkdir(parents=True)
            with self.assertRaises(ValueError):
                terra_checkpoint(root, "march", "original")
            ckpt = folder / "checkpoint__best.pth"
            ckpt.write_bytes(b"model")
            self.assertEqual(terra_checkpoint(root, "march", "original"), ckpt)


if __name__ == "__main__":
    unittest.main()
