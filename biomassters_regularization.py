"""Standard spatial augmentation and validation early stopping for BioMassters."""
import math
import time

import torch

from pangaea.engine.data_preprocessor import Preprocessor
from pangaea.engine.trainer import RegTrainer


def transform_pair(data, rotations, flip):
    def apply(tensor):
        tensor = torch.rot90(tensor, rotations, (-2, -1))
        return tensor.flip(-1) if flip else tensor
    data["image"] = {key: apply(value) for key, value in data["image"].items()}
    data["target"] = apply(data["target"])
    return data


class AugmentedPreprocessor(Preprocessor):
    def __call__(self, data):
        rotations = torch.randint(4, ()).item()
        flip = bool(torch.randint(2, ()).item())
        return super().__call__(transform_pair(data, rotations, flip))


class EarlyStoppingRegTrainer(RegTrainer):
    def __init__(self, *args, patience=10, **kwargs):
        super().__init__(*args, **kwargs)
        if patience < 1:
            raise ValueError("Early stopping patience must be positive")
        self.patience = patience

    def train(self):
        best_epoch = self.start_epoch
        final_epoch = self.n_epochs
        stopped = False
        for epoch in range(self.start_epoch, self.n_epochs):
            metrics, used_time = self.evaluator(self.model, f"epoch {epoch}")
            self.training_stats["eval_time"].update(used_time)
            value = metrics[self.best_metric_key]
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite validation metric")
            previous = self.best_metric
            self.save_best_checkpoint(metrics, epoch)
            if self.best_metric < previous:
                best_epoch = epoch
            if epoch - best_epoch >= self.patience:
                self.logger.info("Early stopping after %d epochs; best validation epoch %d", epoch, best_epoch)
                final_epoch, stopped = epoch, True
                break
            self.logger.info("============ Starting epoch %i ... ============", epoch)
            self.t = time.time()
            self.train_loader.sampler.set_epoch(epoch)
            self.train_one_epoch(epoch)
            if epoch % self.ckpt_interval == 0 and epoch != self.start_epoch:
                self.save_model(epoch)
        if not stopped:
            metrics, used_time = self.evaluator(self.model, "final model")
            self.training_stats["eval_time"].update(used_time)
            self.save_best_checkpoint(metrics, self.n_epochs)
        self.save_model(final_epoch, is_final=True)
