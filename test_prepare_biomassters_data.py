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
            {"chip_id": "0000000a", "split": "train", "satellite": "S2", "filename": "0000000a_S2_06.tif"},
            {"chip_id": "0000000a", "split": "train", "satellite": "S1", "filename": "0000000a_S1_06.tif"},
            {"chip_id": "0000000b", "split": "validate", "satellite": "S2", "filename": "0000000b_S2_06.tif"},
            {"chip_id": "0000000c", "split": "test", "satellite": "S2", "filename": "0000000c_S2_06.tif"},
            {"chip_id": "0000000d", "split": "train", "satellite": "S2", "filename": "0000000d_S2_05.tif"},
        ]
        self.assertEqual(select_chips(rows), {"train": ["0000000a"], "val": ["0000000b"], "test": ["0000000c"]})
        rows.append({"chip_id": "0000000a", "split": "test", "satellite": "S1", "filename": "0000000a_S1_01.tif"})
        with self.assertRaises(ValueError):
            select_chips(rows)

    @unittest.skipUnless(os.environ.get("BIOMASSTERS_ZIP") and os.environ.get("BIOMASSTERS_7ZIP"), "ZIP test executables not supplied")
    def test_extract_from_real_split_zip_without_overwriting(self):
        zip_exe, seven_zip = os.environ["BIOMASSTERS_ZIP"], os.environ["BIOMASSTERS_7ZIP"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source/Volumes/Samsung/DrivenData/train_features"
            source.mkdir(parents=True)
            expected = os.urandom(200_000)
            (source / "0000000a_S2_06.tif").write_bytes(expected)
            archive, data = root / "archives", root / "data"
            for path in (archive, data):
                path.mkdir()
            subprocess.run([zip_exe, "-q", "-0", "-r", "-s", "64k", str(archive / "train_features.zip"), "Volumes"],
                           cwd=root / "source", check=True)
            self.assertTrue((archive / "train_features.z01").exists())
            with patch.object(prep, "ARCHIVES", archive), patch.object(prep, "DATA", data):
                prep.extract_features("train_features.zip", "train_features", ["0000000a"], seven_zip)
                self.assertEqual((data / "train_features/0000000a_S2_06.tif").read_bytes(), expected)
                with self.assertRaises(FileExistsError):
                    prep.extract_features("train_features.zip", "train_features", ["0000000a"], seven_zip)


if __name__ == "__main__":
    unittest.main()
