import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from biomassters_regularization import EarlyStoppingRegTrainer, transform_pair


class RegularizationTest(unittest.TestCase):
    def test_all_spatial_transforms_keep_labels_aligned(self):
        target = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        target[1, 2] = torch.nan
        for rotations in range(4):
            for flip in (False, True):
                result = transform_pair({"image": {"optical": target[None, None].clone()},
                                         "target": target.clone()}, rotations, flip)
                torch.testing.assert_close(result["image"]["optical"][0, 0], result["target"], equal_nan=True)

    def test_early_stopping_waits_for_patience(self):
        trained, saved = [], []
        trainer = SimpleNamespace(start_epoch=0, n_epochs=10, best_metric=float("inf"),
                                  best_metric_key="MSE", patience=2, ckpt_interval=50,
                                  training_stats={"eval_time": Mock()}, model=object(),
                                  train_loader=SimpleNamespace(sampler=Mock()), logger=Mock())
        trainer.evaluator = Mock(side_effect=[({"MSE": 5.0}, 0.1), ({"MSE": 5.1}, 0.1), ({"MSE": 5.2}, 0.1)])
        def save_best(metrics, epoch):
            trainer.best_metric = min(trainer.best_metric, metrics["MSE"])
        trainer.save_best_checkpoint = save_best
        trainer.train_one_epoch = lambda epoch: trained.append(epoch)
        trainer.save_model = lambda epoch, **kwargs: saved.append((epoch, kwargs))
        EarlyStoppingRegTrainer.train(trainer)
        self.assertEqual(trained, [0, 1])
        self.assertEqual(saved, [(2, {"is_final": True})])
        self.assertEqual(trainer.evaluator.call_count, 3)


if __name__ == "__main__":
    unittest.main()
