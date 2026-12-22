#!/usr/bin/env bash
#SBATCH --job-name=bio-data
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run only inside Slurm}"
ROOT="$HOME/tessera-test"
BASE="/scratch/$USER/tessera-biomass-annual-01"
PANGAEA="$HOME/pangaea-bench"
if [[ ! -f "$BASE/environment-ready.txt" ]]; then echo 'Environment not verified' >&2; exit 1; fi
if [[ -e "$BASE/data-ready.txt" ]]; then echo 'Data preparation already completed; refusing to overwrite' >&2; exit 1; fi
cd "$PANGAEA"
export PATH="$PANGAEA/.venv/bin:$PATH" PYTHONPATH="$PANGAEA:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if command -v 7z >/dev/null; then ZIP=$(command -v 7z); else ZIP=$(command -v 7zz); fi
mkdir -p pretrained_models
fetch_weight() {
  local name=$1 sha=$2 url=$3 path="pretrained_models/$1"
  if [[ -f "$path" && ! -f "$path.aria2" ]]; then
    echo "$sha  $path" | sha256sum --check; return
  fi
  echo "Downloading $name with progress and SHA-256 verification"
  aria2c --continue=true --allow-overwrite=false --auto-file-renaming=false --file-allocation=none \
    --summary-interval=2 --console-log-level=notice --max-tries=5 --retry-wait=5 --split=4 --max-connection-per-server=4 \
    "--checksum=sha-256=$sha" --dir "$PANGAEA/pretrained_models" --out "$name" "$url"
  echo "$sha  $path" | sha256sum --check
}
fetch_weight B13_vitl16_mae_ep99.pth 31c5550dd9b29c478869f61180d2d89f72a28a4165e76c75a3c45c591e56a5bc https://huggingface.co/wangyi111/SSL4EO-S12/resolve/main/B13_vitl16_mae_ep99.pth
fetch_weight DOFA_ViT_large_e100.pth ea9910bc026268ca36c30b76fd1169aeaca9ea51af5eaff840a20f150ea03d49 https://huggingface.co/earthflow/DOFA/resolve/main/DOFA_ViT_large_e100.pth
if [[ -e "$ROOT/data/biomassters_archive_01" ]]; then
  python -u "$ROOT/download_biomassters_archives.py" --resume
else
  python -u "$ROOT/download_biomassters_archives.py"
fi
python -u "$ROOT/prepare_biomassters_data.py" --7zip "$ZIP"
python -u "$ROOT/prepare_biomassters_timeseries_data.py" --7zip "$ZIP"
python -u "$ROOT/prepare_biomassters_year_seasons.py"
python -u "$ROOT/hpc/verify_annual_protocol.py"
printf '%s\n' "$SLURM_JOB_ID" > "$BASE/data-ready.txt"
echo 'Annual data and teacher weights verified.'
