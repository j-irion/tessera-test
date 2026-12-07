"""Run one paper-sized synthetic GPU training step for a BioMassters teacher."""
import argparse
import logging
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

SPECS = {
    "ssl4eo": ("ssl4eo_mae_optical_vitl", 4, 1e-5,
               ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]),
    "dofa": ("dofa_large", 4, 1e-5, ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]),
    "terramind": ("terramind_large", 8, 1e-4,
                  ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B10", "B11", "B12"]),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=SPECS)
    args = parser.parse_args()
    encoder_name, batch, lr, bands = SPECS[args.model]
    root = Path.home() / "pangaea-bench"
    cfg = OmegaConf.load(root / "configs/encoder" / (encoder_name + ".yaml"))
    cfg.input_bands = {"optical": bands}
    torch.manual_seed(234)
    encoder = instantiate(cfg)
    encoder.load_encoder_weights(logging.getLogger("smoke"))
    decoder_cfg = OmegaConf.load(root / "configs/decoder/reg_upernet.yaml")
    model = instantiate(decoder_cfg, encoder=encoder, finetune=True).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    images = {"optical": torch.randn((batch, len(bands), 1, 224, 224), device="cuda")}
    labels = torch.ones((batch, 256, 256), device="cuda")
    prediction = model(images, output_shape=(256, 256)).squeeze(1)
    if prediction.shape != labels.shape:
        raise ValueError(f"Prediction/target shape mismatch: {prediction.shape}, {labels.shape}")
    loss = torch.nn.functional.mse_loss(prediction, labels)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite synthetic loss")
    loss.backward()
    gradients = [p.grad for p in encoder.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
        raise ValueError("Encoder has missing or non-finite gradients")
    optimizer.step()
    print(f"{args.model}: full FP32 fine-tuning step passed, batch={batch}, "
          f"loss={loss.item():.4f}, peak={torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
