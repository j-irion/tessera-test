"""Run one paper-sized synthetic GPU training step for a BioMassters teacher."""
import argparse
import logging
import json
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
    "convnext_xl": ("convnext_xlarge_in22k_ft_in1k", 4, 1e-5, ["B4", "B3", "B2"]),
    "resnet50": ("resnet50_a1_in1k", 4, 1e-5, ["B4", "B3", "B2"]),
}


def encoder_config_path(name):
    local = Path(__file__).resolve().parent / "configs/encoder" / (name + ".yaml")
    if local.is_file(): return local
    return Path.home() / "pangaea-bench/configs/encoder" / (name + ".yaml")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=SPECS)
    parser.add_argument("--real", action="store_true", help="Use a prepared BioMassters chip and paper preprocessing")
    parser.add_argument("--three-month", action="store_true", help="Check three separate training observations per chip")
    parser.add_argument("--year", action="store_true", help="Check available annual single-month observations")
    parser.add_argument("--data", type=Path, default=Path.home() / "tessera-test/data/biomassters_paper_01")
    parser.add_argument("--batch-size", type=int, help="Override the paper batch size for a smoke test")
    parser.add_argument("--learning-rate", type=float, help="Override the smoke-test optimizer learning rate")
    parser.add_argument("--max-gpu-gib", type=float, help="Fail if peak allocated GPU memory exceeds this limit")
    args = parser.parse_args()
    encoder_name, batch, lr, bands = SPECS[args.model]
    if args.batch_size is not None:
        if args.batch_size < 1: parser.error("--batch-size must be positive")
        batch = args.batch_size
    root = Path.home() / "pangaea-bench"
    cfg = OmegaConf.load(encoder_config_path(encoder_name))
    cfg.input_bands = {"optical": bands}
    torch.manual_seed(234)
    encoder = instantiate(cfg)
    encoder.load_encoder_weights(logging.getLogger("smoke"))
    decoder_cfg = OmegaConf.load(root / "configs/decoder/reg_upernet.yaml")
    model = instantiate(decoder_cfg, encoder=encoder, finetune=True).cuda().train()
    if args.learning_rate is not None and args.learning_rate <= 0: parser.error("--learning-rate must be positive")
    if args.learning_rate is not None: lr = args.learning_rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    if args.real:
        data = args.data
        stats = json.loads((data / "ready.json").read_text())["statistics"]
        dataset_cfg = OmegaConf.load(root / "configs/dataset/biomassters.yaml")
        dataset_cfg.root_path = str(data)
        if args.three_month and args.year: raise ValueError("Choose one monthly dataset")
        if args.three_month:
            dataset_cfg._target_ = "biomassters_three_month.ThreeMonthBioMassters"
        elif args.year:
            dataset_cfg._target_ = "biomassters_year_seasons.AnnualBioMassters"
        dataset_cfg.multi_temporal, dataset_cfg.temp = 1, 6
        dataset_cfg.data_mean.optical, dataset_cfg.data_std.optical = stats["mean"], stats["std"]
        dataset = instantiate(dataset_cfg, split="train")
        preprocess_cfg = OmegaConf.load(root / "configs/preprocessing/cls_resize.yaml")
        preprocess = instantiate(preprocess_cfg.train, dataset_cfg=dataset_cfg, encoder_cfg=cfg, _recursive_=False)
        samples = [preprocess(dataset[i]) for i in range(3 if args.three_month or args.year else 1)]
        if any(not torch.equal(sample["target"], samples[0]["target"]) for sample in samples):
            raise ValueError("Months of the same chip have different targets")
        images = {key: torch.stack([samples[i % len(samples)]["image"][key] for i in range(batch)]).cuda()
                  for key in samples[0]["image"]}
        labels = torch.stack([samples[i % len(samples)]["target"] for i in range(batch)]).cuda()
        if set(images) != {"optical"} or not torch.isfinite(images["optical"]).all() or not torch.isfinite(labels).all():
            raise ValueError("Invalid real BioMassters preprocessing")
    else:
        images = {"optical": torch.randn((batch, len(bands), 1, int(cfg.input_size), int(cfg.input_size)), device="cuda")}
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
    peak = torch.cuda.max_memory_allocated() / 1024**3
    if args.max_gpu_gib is not None and (args.max_gpu_gib <= 0 or peak > args.max_gpu_gib):
        raise RuntimeError(f"GPU peak {peak:.2f} GiB exceeds limit {args.max_gpu_gib} GiB")
    print(f"{args.model}: {'real' if args.real else 'synthetic'} full FP32 fine-tuning step passed, batch={batch}, "
          f"loss={loss.item():.4f}, peak={peak:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
