"""Extend the live one-seed KD run with exact, disjoint budget partitions."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from biomassters_kd import DATA, RUN, SEED, hash_ids


def make_partitions(chips, first10, first50):
    if len(chips) < 10 or len(chips) != len(set(chips)):
        raise ValueError("Training chip IDs must be unique")
    order = [chips[i] for i in np.random.default_rng(SEED).permutation(len(chips))]
    n10, n50 = len(chips)//10, len(chips)//2
    if first10 != order[:n10] or first50 != order[n10:n10+n50]:
        raise ValueError("Existing subsets do not match the recorded seed and training order")
    rest10 = order[n10:]
    boundaries = np.linspace(0, len(rest10), 10, dtype=int)
    folds10 = [first10] + [rest10[boundaries[i]:boundaries[i+1]] for i in range(9)]
    first50_set = set(first50)
    folds50 = [first50, [chip for chip in order if chip not in first50_set]]
    expected = set(chips)
    for folds in (folds10, folds50):
        flat = [chip for fold in folds for chip in fold]
        if len(flat) != len(chips) or set(flat) != expected or len(set(flat)) != len(flat):
            raise ValueError("Folds do not partition the training chips")
    return folds10, folds50


def main():
    full_path = RUN / "full.json"
    with (DATA / "train_Data_list.csv").open(newline="") as source:
        actual = [r["chip_id"] for r in csv.DictReader(source)]
    full = json.loads(full_path.read_text())["chip_ids"]
    first10 = json.loads((RUN / "random10.json").read_text())["chip_ids"]
    first50 = json.loads((RUN / "random50.json").read_text())["chip_ids"]
    if actual != full:
        raise ValueError("Current training split differs from the original full manifest")
    for split in ("val", "test"):
        with (DATA / f"{split}_Data_list.csv").open(newline="") as source:
            if set(full) & {r["chip_id"] for r in csv.DictReader(source)}:
                raise ValueError(f"Training and {split} chip IDs overlap")
    folds10, folds50 = make_partitions(full, first10, first50)
    names10 = ["random10"] + [f"random10_{i:02}" for i in range(2, 11)]
    names50 = ["random50", "random50_02"]
    new = {name: fold for name, fold in zip(names10[1:], folds10[1:])}
    new[names50[1]] = folds50[1]
    plan_path = RUN / "replication_plan.json"
    paths = [RUN / f"{name}.json" for name in new] + [plan_path]
    if any(p.exists() for p in paths):
        raise FileExistsError("Refusing to overwrite an existing fold or replication plan")
    for name, fold in new.items():
        payload = {"seed": SEED, "method": "uniform random partition without classes", "chip_ids": fold}
        with (RUN / f"{name}.json").open("x") as output:
            json.dump(payload, output, indent=2); output.write("\n")
    plans = {}
    for name, fold in list(zip(names50, folds50)) + list(zip(names10, folds10)):
        path = RUN / f"{name}.json"
        plans[name] = {"count": len(fold), "ordered_chip_ids_sha256": hash_ids(fold),
                       "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with plan_path.open("x") as output:
        json.dump({"seed": SEED, "training_chips": len(full), "source": "March BioMassters training split",
                   "training_order_sha256": hash_ids(full), "random50_partition": names50,
                   "random10_partition": names10, "subsets": plans,
                   "note": "Within each budget folds partition all training chips; different budgets necessarily overlap."}, output, indent=2)
        output.write("\n")
    print("Prepared disjoint 50% halves:", [len(x) for x in folds50], flush=True)
    print("Prepared disjoint 10% folds:", [len(x) for x in folds10], flush=True)
    print(f"Exact IDs and checksums recorded under {RUN}", flush=True)


if __name__ == "__main__":
    main()
