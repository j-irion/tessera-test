#!/usr/bin/env bash
#SBATCH --job-name=bio-teacher
#SBATCH --partition=gpu,h200_short
#SBATCH --nodes=1
#SBATCH --nodelist=gpu[022-024,068-070,072]
#SBATCH --exclude=gpu071
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run only inside Slurm}"
model=${1:?Specify ssl4eo or dofa}
if [[ "$model" != ssl4eo && "$model" != dofa ]]; then echo 'Invalid teacher' >&2; exit 1; fi
ROOT="$HOME/tessera-test"
BASE="/scratch/$USER/tessera-biomass-annual-01"
PANGAEA="$HOME/pangaea-bench"
if [[ ! -f "$BASE/smoke-ready.txt" ]]; then echo 'GPU smoke tests not verified' >&2; exit 1; fi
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
case "$model" in
  ssl4eo) echo '31c5550dd9b29c478869f61180d2d89f72a28a4165e76c75a3c45c591e56a5bc  pretrained_models/B13_vitl16_mae_ep99.pth' | sha256sum --check ;;
  dofa) echo 'ea9910bc026268ca36c30b76fd1169aeaca9ea51af5eaff840a20f150ea03d49  pretrained_models/DOFA_ViT_large_e100.pth' | sha256sum --check ;;
esac
mkdir -p "$ROOT/data/runs/biomassters_year_teachers_hpc_01"
bash "$ROOT/run_biomassters_teachers.sh" --year-model "$model"
python -u "$ROOT/hpc/evaluate_annual_teacher.py" "$model"
echo "Annual $model teacher and seasonal bin evaluation completed."
