import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_biomassters_data as prep
from prepare_biomassters_data import select_chips


class BioMasstersSplitsTest(unittest.TestCase):
    def test_selects_s2_month_six_and_keeps_official_splits(self):
        rows = [
            {"chip_id": "a", "split": "train", "satellite": "S2", "filename": "a_S2_06.tif"},
            {"chip_id": "a", "split": "train", "satellite": "S1", "filename": "a_S1_06.tif"},
            {"chip_id": "b", "split": "validate", "satellite": "S2", "filename": "b_S2_06.tif"},
            {"chip_id": "c", "split": "test", "satellite": "S2", "filename": "c_S2_06.tif"},
            {"chip_id": "d", "split": "train", "satellite": "S2", "filename": "d_S2_05.tif"},
        ]
        self.assertEqual(select_chips(rows), {"train": ["a"], "val": ["b"], "test": ["c"]})
        rows.append({"chip_id": "a", "split": "test", "satellite": "S1", "filename": "a_S1_01.tif"})
        with self.assertRaises(ValueError):
            select_chips(rows)

    @unittest.skipUnless(os.environ.get("BIOMASSTERS_ZIP"), "Info-ZIP executable not supplied")
    def test_extract_from_real_split_zip_without_overwriting(self):
        zip_exe = os.environ["BIOMASSTERS_ZIP"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source/train_features"
            source.mkdir(parents=True)
            expected = os.urandom(200_000)
            (source / "abc_S2_06.tif").write_bytes(expected)
            archive, data, work = root / "archives", root / "data", root / "work"
            for path in (archive, data, work):
                path.mkdir()
            subprocess.run([zip_exe, "-q", "-0", "-r", "-s", "64k", str(archive / "train_features.zip"), "train_features"],
                           cwd=source.parent, check=True)
            self.assertTrue((archive / "train_features.z01").exists())
            with patch.object(prep, "ARCHIVES", archive), patch.object(prep, "DATA", data), patch.object(prep, "WORK", work):
                prep.extract_features("train_features.zip", "train_features", ["abc"], zip_exe)
                self.assertEqual((data / "train_features/abc_S2_06.tif").read_bytes(), expected)
                with self.assertRaises(FileExistsError):
                    prep.extract_features("train_features.zip", "train_features", ["abc"], zip_exe)


if __name__ == "__main__":
    unittest.main()
