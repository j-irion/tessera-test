import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate_common_models import CommonDataset


class CommonMaskTest(unittest.TestCase):
    def test_intersects_reference_and_alpha_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference" / "africa" / "123" / "1.npz"
            alpha = root / "alpha" / "africa" / "123" / "1.npz"
            reference.parent.mkdir(parents=True)
            alpha.parent.mkdir(parents=True)
            target = np.zeros((128, 128), dtype=np.float32)
            target[:2, :2] = [[1, 2], [3, 4]]
            valid = np.ones((128, 128), dtype=bool)
            valid[1, 0] = False
            alpha_valid = np.ones((128, 128), dtype=bool)
            alpha_valid[0, 1] = False
            np.savez(reference, embeddings=np.ones((2, 128, 128)), target=target, valid=valid)
            np.savez(alpha, valid=alpha_valid)
            dataset = CommonDataset([reference], 0, 1, None, None, None, input_channels=2)
            with patch("evaluate_common_models.ALPHA", root / "alpha"):
                _, target, region = dataset[0]
            np.testing.assert_equal(target.numpy()[0, :2, :2], [[1, np.nan], [np.nan, 4]])
            self.assertEqual(region, "africa")


if __name__ == "__main__":
    unittest.main()
