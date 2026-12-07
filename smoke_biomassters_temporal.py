"""Check one FP32 temporal teacher training step at the paper's effective batch size."""
import argparse
import logging
import time
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_temporal import TemporalUPerNet
from smoke_biomassters_teachers import SPECS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=SPECS)
    args = parser.parse_args()
    encoder_name, batch, lr, bands = SPECS[args.model]
    root = Path.home() / "pangaea-bench"
    cfg = OmegaConf.load(root / "configs/encoder" / (encoder_name + ".yaml"))
    cfg.input_bands = {"optical": bands}
    torch.manual_seed(234)
    encoder = instantiate(cfg); encoder.load_encoder_weights(logging.getLogger("smoke"))
    model = TemporalUPerNet(encoder=encoder, finetune=True, channels=512).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    image = torch.randn((batch, len(bands)+1, 12, 224, 224), device="cuda")
    image[:, -1] = 1
    image[0, -1, 2:5] = 0
    labels = torch.ones((batch, 256, 256), device="cuda")
    started = time.monotonic()
    prediction = model({"optical": image}, output_shape=(256, 256)).squeeze(1)
    if prediction.shape != labels.shape:
        raise ValueError(f"Prediction/target mismatch: {prediction.shape}, {labels.shape}")
    loss = torch.nn.functional.mse_loss(prediction, labels)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite synthetic loss")
    loss.backward()
    gradients = [p.grad for p in encoder.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
        raise ValueError("Encoder has missing or non-finite gradients")
    optimizer.step()
    print(f"{args.model}: 12-month FP32 step passed, batch={batch}, "
          f"seconds={time.monotonic()-started:.1f}, peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
