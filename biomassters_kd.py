"""One-seed BioMassters dense student baselines and teacher-only regression KD."""
import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from smoke_biomassters_teachers import SPECS, encoder_config_path

ROOT = Path.home() / "tessera-test/data"
DATA = ROOT / "biomassters_paper_01"
PANGAEA = Path.home() / "pangaea-bench"
TEACHERS = ROOT / "runs/biomassters_singlemonth_regularized_01"
RUN = Path(os.environ.get("BIOMASSTERS_KD_RUN", str(ROOT / "runs/biomassters_kd_random_seed234_01")))
SEED = 234


def subsets(chips, seed=SEED):
    if len(chips) < 10 or len(chips) != len(set(chips)):
        raise ValueError("Training chips must be unique and nonempty")
    order = np.random.default_rng(seed).permutation(len(chips))
    n10, n50 = len(chips)//10, len(chips)//2
    return {"full": list(chips), "random10": [chips[i] for i in order[:n10]],
            "random50": [chips[i] for i in order[n10:n10+n50]]}


def fix_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configurations():
    stats = json.loads((DATA / "ready.json").read_text())["statistics"]
    cfg = OmegaConf.load(PANGAEA / "configs/dataset/biomassters.yaml")
    cfg.root_path = str(DATA); cfg.multi_temporal = 1; cfg.temp = 6
    cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    return cfg


def preprocessor(cfg, bands, input_size=224):
    p = OmegaConf.load(PANGAEA / "configs/preprocessing/cls_resize.yaml")
    encoder_cfg = OmegaConf.create({"input_size": input_size, "input_bands": {"optical": list(bands)}})
    return instantiate(p.val, dataset_cfg=cfg, encoder_cfg=encoder_cfg, _recursive_=False)


def student_bands(cfg):
    return [band for band in cfg.bands.optical if band != "CLP"]


class View(Dataset):
    def __init__(self, dataset, prep, indices, cache=None):
        self.dataset, self.prep, self.indices, self.cache_path = dataset, prep, indices, cache
        self.cache = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = int(self.indices[i]); sample = self.prep(self.dataset[index])
        image = sample["image"]["optical"][:, 0]
        if self.cache_path is None:
            target = sample["target"]
        else:
            if self.cache is None:
                self.cache = np.load(self.cache_path, mmap_mode="r", allow_pickle=False)
            target = torch.from_numpy(np.array(self.cache[index], copy=True))
        if not torch.isfinite(image).all() or not torch.isfinite(target).all():
            raise ValueError(f"Invalid image or target at index {index}")
        return image, target, index


class Student(nn.Module):
    def __init__(self, channels=10):
        super().__init__()
        self.encoder = timm.create_model("mobilenetv3_large_075", pretrained=False, in_chans=channels, features_only=True)
        self.lateral = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in self.encoder.feature_info.channels()[1:])
        self.head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 1, 1))

    def forward(self, image):
        features = self.encoder(image)[1:]
        x = self.lateral[-1](features[-1])
        for layer, feature in zip(reversed(self.lateral[:-1]), reversed(features[:-1])):
            x = F.interpolate(x, size=feature.shape[-2:], mode="bilinear", align_corners=False) + layer(feature)
        x = self.head(x)
        return F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)[:, 0]


def loader(dataset, batch, shuffle=False):
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=4, pin_memory=True, generator=generator)


def ids(dataset):
    return list(dataset.id_list.astype(str))


def hash_ids(chips):
    return hashlib.sha256("\n".join(chips).encode()).hexdigest()


def read_manifest(run, budget):
    contents = (run / f"{budget}.json").read_bytes()
    plan_path = run / "replication_plan.json"
    if budget != "full" and plan_path.exists():
        expected = json.loads(plan_path.read_text())["subsets"][budget]["manifest_sha256"]
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError(f"Subset manifest checksum mismatch: {budget}")
    return json.loads(contents)["chip_ids"]


def prepare_manifests(cfg):
    chips = ids(instantiate(cfg, split="train"))
    if RUN.exists():
        raise FileExistsError(f"Refusing to overwrite {RUN}")
    RUN.mkdir(parents=True, exist_ok=False)
    result = subsets(chips)
    for name, items in result.items():
        (RUN / f"{name}.json").write_text(json.dumps({"seed": SEED, "method": "uniform random without replacement; disjoint budgets" if name != "full" else "full train", "chip_ids": items}, indent=2) + "\n")
    print("Prepared manifests", {k: len(v) for k, v in result.items()}, flush=True)


def hash_annual_observations(dataset):
    chips = ids(dataset)
    rows = (f"{chips[i]}:{month:02d}" for i, month in dataset.observations)
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def cache_teacher(name, cfg, three_month=False, annual=False):
    if three_month and annual: raise ValueError("Choose one cache protocol")
    raw = instantiate(cfg, split="train"); chips = ids(raw)
    if annual:
        from biomassters_year_seasons import AnnualBioMassters
        if not isinstance(raw, AnnualBioMassters) or raw.months != tuple(range(12)):
            raise ValueError("Invalid annual teacher cache dataset")
        ready = json.loads((Path(cfg.root_path) / "ready.json").read_text())
        if hash_annual_observations(raw) != ready["training_observation_sha256"]:
            raise ValueError("Annual training observation order changed")
    if three_month:
        from biomassters_three_month import MONTHS, ThreeMonthBioMassters
        if not isinstance(raw, ThreeMonthBioMassters) or len(raw) != len(chips) * len(MONTHS):
            raise ValueError("Invalid three-month teacher cache dataset")
    expected = json.loads((RUN / "full.json").read_text())["chip_ids"]
    if chips != expected:
        raise ValueError("Training chip ordering changed")
    paths = list((TEACHERS / name).rglob("checkpoint__best.pth"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one best regularized {name} checkpoint")
    directory = RUN / "cache"; directory.mkdir(exist_ok=True)
    path, temporary, marker = directory / f"{name}.npy", directory / f"{name}.npy.part", directory / f"{name}.json"
    if path.exists() or temporary.exists() or marker.exists():
        raise FileExistsError(f"Refusing to overwrite cache for {name}")
    encoder_name, _, _, bands = SPECS[name]
    enc_cfg = OmegaConf.load(encoder_config_path(encoder_name)); enc_cfg.input_bands = {"optical": bands}
    encoder = instantiate(enc_cfg)
    dec_cfg = OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml")
    model = instantiate(dec_cfg, encoder=encoder, finetune=True)
    checkpoint = torch.load(paths[0], map_location="cpu", weights_only=False, mmap=True)
    model.load_state_dict(checkpoint["model"], strict=True); epoch = int(checkpoint["epoch"]); del checkpoint
    model = model.cuda().eval()
    view = View(raw, preprocessor(cfg, bands, int(enc_cfg.input_size)), list(range(len(raw))))
    data = loader(view, 4)
    cache = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(len(raw), 256, 256))
    with torch.inference_mode():
        for image, _, idx in data:
            pred = model({"optical": image.cuda(non_blocking=True).unsqueeze(2)}, output_shape=(256, 256))[:, 0]
            if not torch.isfinite(pred).all(): raise ValueError("Non-finite teacher output")
            cache[idx.numpy()] = pred.cpu().numpy()
            if int(idx[-1])+1 == len(raw) or (int(idx[-1])+1) % 400 == 0:
                print(f"{name} teacher cache {int(idx[-1])+1}/{len(raw)}", flush=True)
    cache.flush(); del cache
    os.replace(temporary, path)
    metadata = {"teacher": name, "checkpoint": str(paths[0]), "epoch": epoch,
                "train_ids_sha256": hash_ids(chips), "shape": [len(raw), 256, 256], "dtype": "float32"}
    if three_month:
        metadata.update({"training_months": list(MONTHS), "order": "chip-major, month-minor"})
    if annual:
        metadata.update({"training_months": list(raw.months), "order": "chip-major, available-month-minor",
                         "train_observations_sha256": hash_annual_observations(raw)})
    marker.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Completed {name} cache {path}", flush=True)


def validate(model, dataloader):
    model.eval(); total = 0.; count = 0
    with torch.inference_mode():
        for image, target, _ in dataloader:
            prediction = model(image.cuda(non_blocking=True)); target = target.cuda(non_blocking=True)
            if not torch.isfinite(prediction).all(): raise ValueError("Non-finite student prediction")
            total += F.mse_loss(prediction, target, reduction="sum").item(); count += target.numel()
    if not count: raise ValueError("No evaluation pixels")
    return total / count


def expand_three_month_indices(indices):
    from biomassters_three_month import MONTHS
    return [i * len(MONTHS) + m for i in indices for m in range(len(MONTHS))]


def seasonal_observation_indices(observations, chip_indices, months):
    selected = set(chip_indices)
    return [j for j, (chip, month) in enumerate(observations) if chip in selected and month in months]


def train(name, budget, cfg, epochs=50, batch_size=8, three_month=False, season=None, annual=False,
          observation_indices=None, eval_season=None):
    if name not in ("supervised", *SPECS): raise ValueError(name)
    if sum((three_month, season is not None, annual)) > 1: raise ValueError("Choose one student protocol")
    if (observation_indices is not None or eval_season is not None) and not annual:
        raise ValueError("Observation sampling and separate evaluation season require annual training")
    path = RUN / "students" / f"{name}_{budget}"
    if path.exists(): raise FileExistsError(f"Refusing to overwrite {path}")
    raw = instantiate(cfg, split="train"); all_ids = ids(raw)
    manifest = read_manifest(RUN, budget)
    lookup = {name: i for i, name in enumerate(all_ids)}
    if len(manifest) != len(set(manifest)) or not set(manifest) <= set(all_ids): raise ValueError("Invalid subset manifest")
    if annual and manifest != all_ids: raise ValueError("Full-year manifest does not match all training chips")
    indices = [lookup[c] for c in manifest]
    if three_month:
        from biomassters_three_month import MONTHS, ThreeMonthBioMassters
        if not isinstance(raw, ThreeMonthBioMassters) or len(raw) != len(all_ids) * len(MONTHS):
            raise ValueError("Three-month training requires the three-month dataset")
        indices = expand_three_month_indices(indices)
    if season is not None or annual:
        from biomassters_year_seasons import AnnualBioMassters, SEASONS
        if (season is not None and season not in SEASONS) or not isinstance(raw, AnnualBioMassters) or raw.months != tuple(range(12)):
            raise ValueError("Seasonal or annual training requires the annual observation dataset")
        ready = json.loads((Path(cfg.root_path) / "ready.json").read_text())
        if hash_annual_observations(raw) != ready["training_observation_sha256"]:
            raise ValueError("Annual training observation order changed")
        months = SEASONS[season] if season is not None else tuple(range(12))
        indices = seasonal_observation_indices(raw.observations, indices, months)
        if observation_indices is not None:
            if (not observation_indices or any(type(i) is not int for i in observation_indices)
                    or len(set(observation_indices)) != len(observation_indices) or not set(observation_indices) <= set(indices)
                    or len({raw.observations[i][0] for i in observation_indices}) != len(manifest)):
                raise ValueError("Invalid annual observation selection")
            indices = list(observation_indices)
        if not indices: raise ValueError("No selected training observations")
    cache = None
    if name != "supervised":
        cache = RUN / "cache" / f"{name}.npy"; meta = json.loads(cache.with_suffix(".json").read_text())
        if meta["train_ids_sha256"] != hash_ids(all_ids) or meta["shape"] != [len(raw), 256, 256]: raise ValueError("Teacher cache provenance mismatch")
        if three_month:
            paths = list((TEACHERS / name).rglob("checkpoint__best.pth"))
            if (meta.get("training_months") != list(MONTHS) or meta.get("order") != "chip-major, month-minor"
                    or len(paths) != 1 or meta.get("checkpoint") != str(paths[0])):
                raise ValueError("Teacher cache month ordering or checkpoint mismatch")
        if season is not None or annual:
            paths = list((TEACHERS / name).rglob("checkpoint__best.pth"))
            if (len(paths) != 1 or meta.get("checkpoint") != str(paths[0]) or meta.get("training_months") != list(range(12))
                    or meta.get("order") != "chip-major, available-month-minor"
                    or meta.get("train_observations_sha256") != hash_annual_observations(raw)):
                raise ValueError("Annual teacher cache observation order or checkpoint mismatch")
        probe = np.load(cache, mmap_mode="r", allow_pickle=False)
        if list(probe.shape) != meta["shape"] or probe.dtype != np.float32: raise ValueError("Teacher cache shape mismatch")
        del probe
    eval_cfg = cfg
    eval_choice = season if season is not None else eval_season
    if eval_choice is not None:
        if eval_choice not in SEASONS: raise ValueError("Invalid evaluation season")
        eval_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        eval_cfg.months = list(SEASONS[eval_choice])
    val = instantiate(eval_cfg, split="val"); test = instantiate(eval_cfg, split="test")
    prep = preprocessor(cfg, student_bands(cfg))
    train_data = View(raw, prep, indices, cache)
    train_loader = loader(train_data, batch_size, True)
    val_loader = loader(View(val, prep, list(range(len(val)))), batch_size)
    test_loader = loader(View(test, prep, list(range(len(test)))), batch_size)
    fix_seed(SEED)
    model = Student(len(student_bands(cfg))).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.05)
    steps = len(train_loader)*epochs
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(steps*.6), int(steps*.9)], gamma=.1)
    path.mkdir(parents=True, exist_ok=False)
    history = []; best = math.inf; best_epoch = 0
    for epoch in range(1, epochs+1):
        model.train(); total = 0.; count = 0
        for image, target, _ in train_loader:
            image = image.cuda(non_blocking=True); target = target.cuda(non_blocking=True)
            pred = model(image); loss = F.mse_loss(pred, target)
            if not torch.isfinite(loss): raise ValueError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); schedule.step()
            total += loss.item()*len(image); count += len(image)
        val_mse = validate(model, val_loader)
        row = {"epoch": epoch, "train_mse": total/count, "val_mse": val_mse, "val_rmse": math.sqrt(val_mse), "lr": optimizer.param_groups[0]["lr"]}
        history.append(row); print(f"{name} {budget}: " + json.dumps(row), flush=True)
        if val_mse < best:
            best, best_epoch = val_mse, epoch
            torch.save(model.state_dict(), path / "student_best.pth.tmp")
            os.replace(path / "student_best.pth.tmp", path / "student_best.pth")
        (path / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    model.load_state_dict(torch.load(path / "student_best.pth", map_location="cuda", weights_only=True))
    test_mse = validate(model, test_loader)
    result = {"method": "supervised_mse" if cache is None else "teacher_only_mse", "teacher": None if cache is None else name,
        "budget": budget, "train_chips": len(manifest), "seed": SEED, "epochs": epochs, "batch_size": batch_size,
        "student": "mobilenetv3_large_075_fpn", "student_bands": student_bands(cfg), "best_epoch": best_epoch,
        "best_val_mse": best, "test_mse": test_mse, "test_rmse": math.sqrt(test_mse)}
    if three_month:
        result.update({"train_observations": len(indices), "training_months": list(MONTHS), "evaluation_month": 6})
    if season is not None or annual:
        result.update({"season": season if season is not None else "year", "training_months": list(months),
                       "train_chips": len({raw.observations[i][0] for i in indices}), "train_observations": len(indices),
                       "validation_chips": len({v[0] for v in val.observations}), "validation_observations": len(val),
                       "test_chips": len({v[0] for v in test.observations}), "test_observations": len(test)})
    if observation_indices is not None:
        result.update({"sampled_observations_sha256": hashlib.sha256("\n".join(map(str, indices)).encode()).hexdigest(),
                       "validation_season": eval_choice, "test_season": eval_choice})
    (path / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("manifests")
    cache = sub.add_parser("cache"); cache.add_argument("teacher", choices=SPECS)
    student = sub.add_parser("train"); student.add_argument("method", choices=("supervised", *SPECS))
    student.add_argument("budget", choices=("full", "median90", "random50", "random10", "random50_02", *(f"random10_{i:02}" for i in range(2, 11))))
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    fix_seed(SEED); cfg = configurations()
    if args.action == "manifests": prepare_manifests(cfg)
    elif args.action == "cache": cache_teacher(args.teacher, cfg)
    else: train(args.method, args.budget, cfg)


if __name__ == "__main__":
    main()
