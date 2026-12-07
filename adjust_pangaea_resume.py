"""Copy a pre-epoch PANGAEA best checkpoint with the correct resume boundary."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import torch


def corrected_epoch(checkpoint, train_samples, batch_size):
    steps = train_samples // batch_size
    if not steps:
        raise ValueError("Training set is smaller than the drop-last batch size")
    updates = checkpoint["lr_scheduler"]["last_epoch"]
    epoch = checkpoint["epoch"]
    if updates != epoch * steps or epoch < 1:
        raise ValueError(f"Checkpoint is not a pre-epoch best checkpoint: epoch={epoch}, updates={updates}, steps={steps}")
    return epoch - 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--ready", type=Path, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    args = p.parse_args()
    if args.destination.exists():
        raise FileExistsError(f"Refusing to overwrite {args.destination}")
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    samples = json.loads(args.ready.read_text())["splits"]["train"]
    original = checkpoint["epoch"]
    checkpoint["epoch"] = corrected_epoch(checkpoint, samples, args.batch_size)
    fd, temporary = tempfile.mkstemp(prefix=".resume-", suffix=".pt", dir=args.destination.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(checkpoint, f)
        os.link(temporary, args.destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(f"Preserved {args.source}; wrote {args.destination}; "
          f"{original} completed epochs, next training epoch index {checkpoint['epoch'] + 1}", flush=True)


if __name__ == "__main__":
    main()
