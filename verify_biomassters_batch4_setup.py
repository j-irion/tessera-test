"""Verify siena04 inputs, source snapshot, weights and CUDA before batch-4 reruns."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys

COMMIT = "ca19b837a16797cd809225225b671473c7c93768"
WEIGHTS = {
    "pretrained_models/TerraMind_v1_large.pt": "a1c6b567ce6862c7ac07181551add840edce52f652abccfe5f17d23544060f81",
    "pretrained_models/B13_vitl16_mae_ep99.pth": "31c5550dd9b29c478869f61180d2d89f72a28a4165e76c75a3c45c591e56a5bc",
    "pretrained_models/DOFA_ViT_large_e100.pth": "ea9910bc026268ca36c30b76fd1169aeaca9ea51af5eaff840a20f150ea03d49",
    "data/pretrained_cnn_01/resnet50_a1.safetensors": "773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb",
    "data/pretrained_cnn_01/convnext_xlarge.safetensors": "e4bc40be9fa94477e6c560ad823627e531a81985166920c7062baf1e00649aef",
}
TERRAMIND_CONFIG_SHA = "61f1102952529761f65e28550bbce08f7c871045cde5299fbc35544929fbcc4b"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hashes(root, expected):
    for name, digest in expected.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Checksum or file identity mismatch: {path}")


def verify_ready(path):
    data = json.loads(path.read_text())
    stats = data["statistics"]
    for key in ("mean", "std"):
        values = stats[key]
        if len(values) != 11 or not all(math.isfinite(v) and (key != "std" or v > 0) for v in values):
            raise ValueError(f"Invalid normalization: {path}")
    for split, count in data["splits"].items():
        lines = (path.parent / f"{split}_Data_list.csv").read_text().splitlines()
        if len(lines) - 1 != count:
            raise ValueError(f"Split count mismatch: {path} {split}")


def verify_sources(root, pangaea):
    head = subprocess.check_output(["git", "-C", str(pangaea), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise ValueError(f"PANGAEA commit differs: {head}")
    diff = subprocess.check_output(
        ["git", "-C", str(pangaea), "diff", "--binary", "--", "pangaea/run.py", "pangaea/datasets/base.py"]
    )
    if diff != (root / "hpc/pangaea_siena.patch").read_bytes():
        raise ValueError("PANGAEA source changes differ from recorded patch")
    for name in ("ssl4eo_mae_optical_vitl", "dofa_large"):
        rel = Path("configs/encoder") / f"{name}.yaml"
        if (pangaea / rel).read_bytes() != (root / "hpc/pangaea_overrides" / rel).read_bytes():
            raise ValueError(f"Encoder config differs: {name}")
    if sha256(pangaea / "configs/encoder/terramind_large.yaml") != TERRAMIND_CONFIG_SHA:
        raise ValueError("TerraMind encoder configuration differs")


def verify_environment():
    import torch
    import torchvision
    if sys.version_info[:3] != (3, 11, 16):
        raise RuntimeError(f"Unexpected Python version: {sys.version}")
    if torch.__version__ != "2.11.0+cu128" or torchvision.__version__ != "0.26.0+cu128" or torch.version.cuda != "12.8":
        raise RuntimeError(f"Unexpected torch/CUDA versions: {torch.__version__} {torchvision.__version__} {torch.version.cuda}")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable")
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if any(name != "NVIDIA L4" for name in names):
        raise RuntimeError(f"Unexpected GPU hardware: {names}")
    return {"python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda, "gpus": names,
            "versions": {name: importlib.metadata.version(name) for name in
                         ("timm", "rasterio", "hydra-core", "numpy", "pandas")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "tessera-test")
    parser.add_argument("--pangaea", type=Path, default=Path.home() / "pangaea-bench")
    args = parser.parse_args()
    root, pangaea = args.root.resolve(), args.pangaea.resolve()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if dirty:
        raise ValueError(f"Project checkout has uncommitted tracked changes: {dirty}")
    expected = json.loads((root / "manifests/biomassters_batch4_siena04_inputs.json").read_text())
    verify_hashes(root, expected)
    for name in expected:
        if name.endswith("ready.json"):
            verify_ready(root / name)
    verify_sources(root, pangaea)
    weight_paths = {name: pangaea / name if name.startswith("pretrained_models/") else root / name for name in WEIGHTS}
    for name, path in weight_paths.items():
        if not path.is_file() or sha256(path) != WEIGHTS[name]:
            raise ValueError(f"Pretrained weight checksum mismatch: {path}")
    environment = verify_environment()
    summary = {"inputs_checked": len(expected), "weights_checked": len(WEIGHTS), "environment": environment}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
