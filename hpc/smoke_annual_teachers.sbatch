#!/usr/bin/env bash
#SBATCH --job-name=bio-smoke
#SBATCH --partition=gpu_short,h200_short
#SBATCH --nodes=1
#SBATCH --nodelist=gpu[026-027,068-070,072]
#SBATCH --exclude=gpu071
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run only inside Slurm}"
ROOT="$HOME/tessera-test"
BASE="/scratch/$USER/tessera-biomass-annual-01"
PANGAEA="$HOME/pangaea-bench"
if [[ ! -f "$BASE/data-ready.txt" ]]; then echo 'Data preparation not verified' >&2; exit 1; fi
cd "$PANGAEA"
export PATH="$PANGAEA/.venv/bin:$PATH" PYTHONPATH="$PANGAEA:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((8, 0), (9, 0)):
    raise RuntimeError('Expected an A100 or H200 compatible with the siena09 PyTorch build')
print('Device:', torch.cuda.get_device_name(), 'capability:', torch.cuda.get_device_capability(), flush=True)
PY
python -u "$ROOT/hpc/verify_annual_protocol.py"
for model in ssl4eo dofa; do
  echo "=== Real annual training smoke test: $model ==="
  python -u "$ROOT/smoke_biomassters_teachers.py" "$model" --real --year --data "$ROOT/data/biomassters_year_seasons_01/teacher"
done
printf '%s\n' "$SLURM_JOB_ID" > "$BASE/smoke-ready.txt"
echo 'Both annual teacher GPU smoke tests completed.'
