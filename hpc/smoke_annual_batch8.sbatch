#!/usr/bin/env bash
#SBATCH --job-name=bio-batch8-smoke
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
if [[ ! -f "$BASE/smoke-ready.txt" ]]; then echo 'Original annual smoke tests not verified' >&2; exit 1; fi
cd "$PANGAEA"
export PATH="$PANGAEA/.venv/bin:$PATH" PYTHONPATH="$PANGAEA:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -u "$ROOT/hpc/verify_annual_protocol.py"
for model in ssl4eo dofa; do
  echo "=== Real annual batch-8 GPU smoke: $model ==="
  python -u "$ROOT/smoke_biomassters_teachers.py" "$model" --real --year --batch-size 8 --max-gpu-gib 32 --data "$ROOT/data/biomassters_year_seasons_01/teacher"
done
echo 'Both annual batch-8 GPU smoke tests completed.'
