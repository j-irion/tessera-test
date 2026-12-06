"""Prepare TerraMind single-scene embeddings, preserving exclusions and retryable failures."""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from benchmark_terramind_single_scene import ROOT, prepare, sample_paths


def latest_records(path):
    if not path.exists():
        return {}
    result = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            result[row["path"]] = row
    return result


def worker(index, paths, output, dates):
    torch.set_num_threads(2)
    record_path = output / f"worker_{index:02d}.jsonl"
    previous = latest_records(record_path)
    pending = [p for p in paths if previous.get(str(p), {}).get("status") not in
               {"prepared", "no_clear_scene", "no_common_labels"}]
    if not pending:
        print(f"Worker {index}: nothing to process", flush=True)
        return
    cfg = OmegaConf.load(Path.home() / "pangaea-bench/configs/encoder/terramind_large.yaml")
    started = time.monotonic()
    model = instantiate(cfg).cuda().eval()
    print(f"Worker {index}: model ready in {time.monotonic() - started:.1f}s, {len(pending)} patches", flush=True)
    for number, path in enumerate(pending, 1):
        started = time.monotonic()
        dest = output / "patches" / path.parts[-3] / path.parent.name / path.name
        try:
            if dest.exists():
                with np.load(dest, allow_pickle=False) as data:
                    if data["features"].shape != (1024, 14, 14) or not np.isfinite(data["target"]).any():
                        raise ValueError(f"Invalid existing output {dest}")
                    result = {"status": "prepared", "recovered": True, "output": str(dest),
                              "common_labels": int(np.isfinite(data["target"]).sum())}
            else:
                acquired = datetime.strptime(dates[path.parent.name], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
                for attempt in range(3):
                    try:
                        result = prepare(path, acquired, model, output_root=output, verbose=False)
                        break
                    except (OSError, RuntimeError) as exc:
                        if attempt == 2:
                            raise
                        print(f"Worker {index}: retry {attempt + 1} for {path}: {exc}", flush=True)
                        time.sleep(2 ** attempt)
        except Exception as exc:
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        result.update(path=str(path), region=path.parts[-3], worker=index, wall_seconds=time.monotonic()-started)
        with record_path.open("a") as f:
            f.write(json.dumps(result) + "\n")
        print(f"Worker {index}: {number}/{len(pending)} ({100*number/len(pending):.1f}%) "
              f"{result['status']} {result['wall_seconds']:.1f}s {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data/terramind_single_scene_full_01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sample", action="store_true", help="Benchmark the existing 49-patch stratified sample")
    parser.add_argument("--resume", action="store_true", help="Resume a matching incomplete run")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; not starting extraction")
    all_paths = sorted((ROOT / "data/prepared").glob("*/*/*.npz"))
    if not all_paths:
        raise ValueError("No prepared HyBiomass patches")
    paths = [p for _, _, p in sample_paths(all_paths)] if args.sample else all_paths
    config = {"workers": args.workers, "sample": args.sample,
              "protocol": "S2 L2A, +/-30 days, nearest 3 scenes, >=95% buffered clear coverage",
              "paths": [str(p) for p in paths]}
    if args.resume:
        if json.loads((args.output / "manifest.json").read_text()) != config:
            raise ValueError("Cannot resume with different input paths, workers, or protocol")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    with (ROOT / "data/hybiomass_tiles_datetime_ids.csv").open() as f:
        dates = {row["tile_index"]: row["datetime_id"] for row in csv.DictReader(f)}
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=worker, args=(i, paths[i::args.workers], args.output, dates))
                 for i in range(args.workers)]
    started = time.monotonic()
    for p in processes:
        p.start()
    for p in processes:
        p.join()
    records = {}
    for i in range(args.workers):
        records.update(latest_records(args.output / f"worker_{i:02d}.jsonl"))
    counts = Counter(r["status"] for r in records.values())
    print(f"Finished: {len(records)}/{len(paths)} recorded; {dict(counts)}; "
          f"{time.monotonic()-started:.1f}s. Outputs: {args.output}", flush=True)
    if any(p.exitcode != 0 for p in processes) or len(records) != len(paths) or counts["error"]:
        raise SystemExit("Incomplete run; preserve outputs and use --resume after fixing the error")


if __name__ == "__main__":
    main()
