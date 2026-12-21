"""Select a season-balanced annual sample matching the spring student budget."""
import hashlib
import json
from pathlib import Path

import numpy as np
from hydra.utils import instantiate

import biomassters_kd as kd
from biomassters_year_seasons import SEASONS
from prepare_biomassters_year_seasons import OUTPUT as DATA

ROOT = Path.home() / "tessera-test/data/runs"
SOURCE = ROOT / "biomassters_year_seasons_01"
OUTPUT = ROOT / "biomassters_year_matched_01"
QUOTAS = {"winter": 5108, "spring": 5109, "summer": 5108, "autumn": 5108}


def select_observations(observations, chip_count, quotas, seed=234):
    if set(quotas) != set(SEASONS) or any(v < 1 for v in quotas.values()): raise ValueError("Invalid seasonal quotas")
    month_to_season = {m: s for s, months in SEASONS.items() for m in months}
    per_chip = [[] for _ in range(chip_count)]; per_season = {s: [] for s in SEASONS}
    if len(set(observations)) != len(observations): raise ValueError("Duplicate chip-month observations")
    for i, (chip, month) in enumerate(observations):
        if chip not in range(chip_count) or month not in month_to_season: raise ValueError("Invalid chip-month observation")
        per_chip[chip].append(i); per_season[month_to_season[month]].append(i)
    if any(not items for items in per_chip): raise ValueError("A training chip has no observations")
    rng = np.random.default_rng(seed)
    selected = {int(rng.choice(items)) for items in per_chip}
    for season in SEASONS:
        already = sum(i in selected for i in per_season[season])
        candidates = [i for i in per_season[season] if i not in selected]
        needed = quotas[season] - already
        if needed < 0 or needed > len(candidates): raise ValueError(f"Cannot meet {season} quota")
        selected.update(map(int, rng.choice(candidates, size=needed, replace=False)))
    result = sorted(selected)
    if len(result) != sum(quotas.values()) or len({observations[i][0] for i in result}) != chip_count:
        raise ValueError("Selected observations do not satisfy the budget and chip coverage")
    return result


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    cfg = kd.configurations(); cfg._target_ = "biomassters_year_seasons.AnnualBioMassters"
    cfg.root_path = str(DATA / "students")
    ready = json.loads((DATA / "students/ready.json").read_text())
    stats = ready["statistics"]; cfg.data_mean.optical = stats["mean"]; cfg.data_std.optical = stats["std"]
    raw = instantiate(cfg, split="train"); chips = kd.ids(raw)
    source_students = SOURCE / "students"
    plan = json.loads((source_students / "replication_plan.json").read_text())
    full = source_students / "full.json"
    if hashlib.sha256(full.read_bytes()).hexdigest() != plan["subsets"]["full"]["manifest_sha256"]:
        raise ValueError("Annual training-chip manifest checksum mismatch")
    if json.loads(full.read_text())["chip_ids"] != chips or kd.hash_annual_observations(raw) != ready["training_observation_sha256"]:
        raise ValueError("Annual training observations differ from saved manifest")
    spring = json.loads((source_students / "students/supervised_spring/metrics.json").read_text())
    if (spring["train_chips"] != len(chips) or spring["train_observations"] != sum(QUOTAS.values())
            or spring["validation_observations"] != 4209 or spring["seed"] != kd.SEED
            or spring["epochs"] != 50 or spring["batch_size"] != 8):
        raise ValueError("Unexpected spring reference protocol")
    cache = source_students / "cache"; meta = json.loads((cache / "terramind.json").read_text())
    checkpoints = list((SOURCE / "teacher/terramind").rglob("checkpoint__best.pth"))
    if (len(checkpoints) != 1 or meta["checkpoint"] != str(checkpoints[0]) or meta["train_ids_sha256"] != kd.hash_ids(chips)
            or meta["train_observations_sha256"] != kd.hash_annual_observations(raw) or meta["shape"] != [len(raw), 256, 256]
            or meta["training_months"] != list(range(12)) or meta["order"] != "chip-major, available-month-minor"):
        raise ValueError("Annual teacher cache does not match training observations")
    array = np.load(cache / "terramind.npy", mmap_mode="r", allow_pickle=False)
    if list(array.shape) != meta["shape"] or array.dtype != np.float32: raise ValueError("Invalid annual teacher cache")
    del array
    indices = select_observations(raw.observations, len(chips), QUOTAS, kd.SEED)
    tokens = [f"{chips[raw.observations[i][0]]}:{raw.observations[i][1]:02d}" for i in indices]
    selected_hash = hashlib.sha256("\n".join(tokens).encode()).hexdigest()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "cache").symlink_to(cache, target_is_directory=True)
    manifest = OUTPUT / "matched_year.json"
    with manifest.open("x") as f:
        json.dump({"seed": kd.SEED, "chip_ids": chips}, f, indent=2); f.write("\n")
    selection = OUTPUT / "selection.json"
    with selection.open("x") as f:
        json.dump({"seed": kd.SEED, "method": "one random image per chip, then random seasonal quota fill",
                   "indices": indices, "chip_months": tokens, "season_quotas": QUOTAS,
                   "training_observation_sha256": ready["training_observation_sha256"],
                   "selected_observation_sha256": selected_hash}, f, indent=2); f.write("\n")
    replication = {"subsets": {"matched_year": {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}},
                   "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
                   "spring_reference": str(source_students / "students/supervised_spring/metrics.json"),
                   "training_chips": len(chips), "training_observations": len(indices),
                   "validation": "spring on common chips", "normalization": "full-year training imagery"}
    with (OUTPUT / "replication_plan.json").open("x") as f:
        json.dump(replication, f, indent=2); f.write("\n")
    print(f"Prepared {len(indices)} observations across {len(chips)} training chips: {QUOTAS}", flush=True)


if __name__ == "__main__":
    main()
