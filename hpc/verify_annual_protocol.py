"""Fail closed if HPC data or software differ from the saved annual-teacher setup."""
import importlib.metadata
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "tessera-test"
PANGAEA = Path.home() / "pangaea-bench"
REFERENCE = ROOT / "manifests/biomassters_year_seasons_01"
DATA = ROOT / "data/biomassters_year_seasons_01"
COMMIT = "ca19b837a16797cd809225225b671473c7c93768"


def verify_ready(current, reference):
    for key in ("splits", "training_observation_sha256", "year_months", "seasons"):
        if current[key] != reference[key]: raise ValueError(f"Annual data mismatch: {key}")
    for key in ("mean", "std"):
        a, b = current["statistics"][key], reference["statistics"][key]
        if len(a) != len(b) or any(not math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-8) for x, y in zip(a, b)):
            raise ValueError(f"Annual normalization mismatch: {key}")
    if current["statistics"]["pixels"] != reference["statistics"]["pixels"]:
        raise ValueError("Annual normalization pixel count mismatch")


def main():
    import torch
    from prepare_biomassters_year_seasons import read_ids
    if sys.version_info[:3] != (3, 11, 16) or torch.__version__ != "2.14.0+cu130" or torch.version.cuda != "13.0":
        raise ValueError(f"Unexpected Python/PyTorch/CUDA: {sys.version} {torch.__version__} {torch.version.cuda}")
    if subprocess.check_output(["git", "-C", str(PANGAEA), "rev-parse", "HEAD"], text=True).strip() != COMMIT:
        raise ValueError("PANGAEA commit differs from siena09")
    diff = subprocess.check_output(["git", "-C", str(PANGAEA), "diff", "--binary", "--", "pangaea/run.py", "pangaea/datasets/base.py"])
    if diff != (ROOT / "hpc/pangaea_siena.patch").read_bytes(): raise ValueError("PANGAEA source modifications differ")
    for name in ("ssl4eo_mae_optical_vitl", "dofa_large"):
        rel = Path("configs/encoder") / f"{name}.yaml"
        if (PANGAEA / rel).read_bytes() != (ROOT / "hpc/pangaea_overrides" / rel).read_bytes():
            raise ValueError(f"Encoder configuration differs: {name}")
    current = json.loads((DATA / "teacher/ready.json").read_text())
    reference = json.loads((REFERENCE / "teacher_ready.json").read_text())
    verify_ready(current, reference)
    for split, name in (("train", "train_Data_list.csv"), ("val", "teacher_val_Data_list.csv"), ("test", "test_Data_list.csv")):
        if read_ids(DATA / "teacher" / f"{split}_Data_list.csv") != read_ids(REFERENCE / name):
            raise ValueError(f"Annual chip IDs or order differ: {split}")
    actual_coverage = json.loads((DATA / "coverage.json").read_text())["splits"]
    expected_coverage = json.loads((REFERENCE / "coverage.json").read_text())["splits"]
    for split in ("train", "val", "test"):
        for key in ("chips", "observations", "observation_sha256"):
            if actual_coverage[split][key] != expected_coverage[split][key]:
                raise ValueError(f"Annual observations differ: {split}/{key}")
    print("Annual splits, observation order, normalization, PANGAEA snapshot and Python/CUDA match siena09.", flush=True)
    print("Versions:", {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "timm", "numpy", "rasterio")}, flush=True)


if __name__ == "__main__": main()
