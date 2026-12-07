import unittest
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from smoke_biomassters_teachers import SPECS


class BioMasstersPreprocessingTest(unittest.TestCase):
    def test_paper_style_optical_preprocessing_for_all_teachers(self):
        root = Path.home() / "pangaea-bench"
        preprocessing = OmegaConf.load(root / "configs/preprocessing/cls_resize.yaml")
        for name, (encoder_name, _, _, bands) in SPECS.items():
            with self.subTest(model=name):
                dataset = OmegaConf.load(root / "configs/dataset/biomassters.yaml")
                dataset.multi_temporal = 1
                dataset.data_mean.optical = [1.0] * 11
                dataset.data_std.optical = [2.0] * 11
                cfg = OmegaConf.load(root / "configs/encoder" / (encoder_name + ".yaml"))
                cfg.input_bands = {"optical": bands}
                preprocess = instantiate(preprocessing.train, dataset_cfg=dataset, encoder_cfg=cfg, _recursive_=False)
                data = {"image": {"optical": torch.full((11, 1, 256, 256), 3.0),
                                  "sar": torch.zeros((4, 1, 256, 256))},
                        "target": torch.ones((256, 256)), "metadata": {}}
                result = preprocess(data)
                self.assertEqual(set(result["image"]), {"optical"})
                self.assertEqual(tuple(result["image"]["optical"].shape), (len(bands), 1, 224, 224))
                self.assertEqual(tuple(result["target"].shape), (256, 256))
                self.assertTrue(torch.isfinite(result["image"]["optical"]).all())
                self.assertAlmostEqual(result["image"]["optical"][bands.index("B2"), 0, 0, 0].item(), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
