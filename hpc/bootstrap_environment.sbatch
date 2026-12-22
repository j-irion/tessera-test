#!/usr/bin/env bash
#SBATCH --job-name=bio-env
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run only inside Slurm}"
ROOT="$HOME/tessera-test"
BASE="/scratch/$USER/tessera-biomass-annual-01"
PANGAEA="$HOME/pangaea-bench"
export MAMBA_ROOT_PREFIX="$BASE/mamba-root"
if [[ -e "$BASE" || -L "$BASE" || -e "$PANGAEA" || -L "$PANGAEA" || -e "$ROOT/data" || -L "$ROOT/data" ]]; then
  echo 'An HPC setup path already exists; refusing to overwrite or mix data.' >&2; exit 1
fi
if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then echo 'Repository has uncommitted changes; refusing setup.' >&2; exit 1; fi
mkdir -p "/scratch/$USER"; mkdir "$BASE"; mkdir "$BASE/data" "$BASE/bin"
ln -s "$BASE/data" "$ROOT/data"
echo "=== Bootstrap tools on $(hostname), job $SLURM_JOB_ID ==="
curl --fail --location --retry 3 --progress-meter https://micro.mamba.pm/api/micromamba/linux-64/latest -o "$BASE/micromamba.tar.bz2"
tar -xjf "$BASE/micromamba.tar.bz2" -C "$BASE/bin" --strip-components=1 bin/micromamba
"$BASE/bin/micromamba" --version
"$BASE/bin/micromamba" create -y -p "$BASE/env" -c conda-forge 'python=3.11.16' pip aria2 7zip
export PATH="$BASE/env/bin:$PATH"
command -v aria2c
if command -v 7z >/dev/null; then command -v 7z; elif command -v 7zz >/dev/null; then command -v 7zz; else echo '7-Zip not installed' >&2; exit 1; fi
printf '=== Clone pinned PANGAEA ===\n'
GIT_TERMINAL_PROMPT=0 git clone --progress https://github.com/VMarsocci/pangaea-bench.git "$BASE/pangaea-bench"
git -C "$BASE/pangaea-bench" checkout --detach ca19b837a16797cd809225225b671473c7c93768
git -C "$BASE/pangaea-bench" apply --check "$ROOT/hpc/pangaea_siena.patch"
git -C "$BASE/pangaea-bench" apply "$ROOT/hpc/pangaea_siena.patch"
for name in ssl4eo_mae_optical_vitl dofa_large; do
  dest="$BASE/pangaea-bench/configs/encoder/$name.yaml"
  if [[ -e "$dest" ]]; then echo "Encoder config already exists: $dest" >&2; exit 1; fi
  cp "$ROOT/hpc/pangaea_overrides/configs/encoder/$name.yaml" "$dest"
done
ln -s "$BASE/pangaea-bench" "$PANGAEA"
ln -s "$BASE/env" "$PANGAEA/.venv"
printf 'export GEO_BENCH_DIR="${GEO_BENCH_DIR:-$HOME/pangaea-bench/geobench}"\n' > "$PANGAEA/env.sh"
export PIP_DISABLE_PIP_VERSION_CHECK=1
"$PANGAEA/.venv/bin/python" -m pip install --progress-bar on --no-deps --extra-index-url https://download.pytorch.org/whl/cu130/ -r "$ROOT/hpc/requirements-siena.txt"
"$PANGAEA/.venv/bin/python" -m pip install --progress-bar on --no-deps -e "$PANGAEA"
"$PANGAEA/.venv/bin/python" -m pip check > "$BASE/pip-check.txt" 2>&1 || true
"$PANGAEA/.venv/bin/python" - "$BASE/pip-check.txt" <<'PY'
import sys
from pathlib import Path
lines = Path(sys.argv[1]).read_text().splitlines()
expected = 'geobench 0.0.1 has requirement pandas<2.0.0,>=1.5.3, but you have pandas 2.2.3.'
if lines != [expected]: raise RuntimeError(f'Unexpected dependency differences: {lines}')
print('Matched the existing siena09 geobench/pandas dependency warning.', flush=True)
PY
"$PANGAEA/.venv/bin/python" - <<'PY'
import sys, torch
if sys.version_info[:3] != (3, 11, 16): raise RuntimeError(f'Unexpected Python: {sys.version}')
if torch.__version__ != '2.14.0+cu130' or torch.version.cuda != '13.0':
    raise RuntimeError(f'Unexpected PyTorch/CUDA build: {torch.__version__} / {torch.version.cuda}')
print('Python', sys.version, 'PyTorch', torch.__version__, 'CUDA', torch.version.cuda, flush=True)
PY
printf '%s\n' "$SLURM_JOB_ID" > "$BASE/environment-ready.txt"
echo 'Environment bootstrap completed.'
