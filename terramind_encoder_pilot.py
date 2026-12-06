"""Verify the existing pretrained TerraMind encoder produces spatial GPU features."""
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from pathlib import Path


def main():
    root = Path.home() / "pangaea-bench"
    with initialize_config_dir(version_base=None, config_dir=str(root / "configs")):
        config = compose(config_name="train", overrides=["encoder=terramind_large"])
    model = instantiate(config.encoder).cuda().eval()
    print("Pretrained TerraMind encoder loaded", flush=True)
    x = torch.zeros((1, 12, 1, 224, 224), device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        features = model({"optical": x})
    for i, feature in enumerate(features):
        print(f"Feature {i}: shape={tuple(feature.shape)}, finite={torch.isfinite(feature).all().item()}", flush=True)
        assert torch.isfinite(feature).all()
    assert features[-1].shape[-2:] == (14, 14), f"Unexpected output shape: {features[-1].shape}"
    print("Spatial TerraMind GPU pilot passed", flush=True)


if __name__ == "__main__":
    main()
