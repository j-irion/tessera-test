"""Download the public BioMassters release with resumable, checksum-verified progress."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import requests

REPO = "ibm-nasa-geospatial/BioMassters"
REVISION = "fa69b35fa571653c0f0ba051775fbb8c0429214c"
ROOT = Path.home() / "tessera-test/data/biomassters_archive_01"
NAMES = (["biomassters_chip_tracker.csv", "train_agbm.zip", "test_agbm.tar"] +
         [f"train_features.z{i:02d}" for i in range(1, 14)] + ["train_features.zip"] +
         [f"test_features_splits.z{i:02d}" for i in range(1, 5)] + ["test_features_splits.zip"])


def select_files(entries):
    by_name = {item["path"]: item for item in entries}
    result = []
    for name in NAMES:
        entry = by_name[name]
        if "lfs" not in entry or entry["lfs"]["size"] != entry["size"]:
            raise ValueError(f"Missing reliable SHA-256 metadata for {name}")
        result.append({"name": name, "size": entry["size"], "sha256": entry["lfs"]["oid"]})
    return result


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume this exact previously started download")
    args = parser.parse_args()
    if not shutil.which("aria2c"):
        raise RuntimeError("aria2c is required for visible download progress and safe resume")
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}?recursive=false"
    response = requests.get(url, timeout=60); response.raise_for_status()
    files = select_files(response.json())
    manifest = {"repo": REPO, "revision": REVISION, "files": files}
    if args.resume:
        if json.loads((ROOT / "manifest.json").read_text()) != manifest:
            raise ValueError("Download manifest differs; refusing to alter existing files")
    else:
        ROOT.mkdir(parents=True, exist_ok=False)
        (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for index, item in enumerate(files, 1):
        path = ROOT / item["name"]
        control = ROOT / (item["name"] + ".aria2")
        if path.exists() and not control.exists():
            print(f"[{index}/{len(files)}] Checking existing {item['name']} ({path.stat().st_size} bytes)", flush=True)
            if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
                raise ValueError(f"Existing file is incomplete or differs; preserving {path}")
            continue
        print(f"[{index}/{len(files)}] Downloading {item['name']} ({item['size']:,} bytes)", flush=True)
        source = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{item['name']}"
        subprocess.run(["aria2c", "--continue=true", "--allow-overwrite=false", "--auto-file-renaming=false",
                        "--file-allocation=none", "--summary-interval=2", "--console-log-level=notice",
                        "--max-tries=5", "--retry-wait=5", "--split=4", "--max-connection-per-server=4",
                        f"--checksum=sha-256={item['sha256']}", "--dir", str(ROOT), "--out", item["name"], source], check=True)
        if not path.exists() or path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError(f"Download checksum/size failed; preserving {path}")
    print(f"All BioMassters archives verified in {ROOT}", flush=True)


if __name__ == "__main__":
    main()
