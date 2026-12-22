#!/usr/bin/env bash
#SBATCH --job-name=bio-pytorch-probe
#SBATCH --partition=gpu_short,h200_short
#SBATCH --nodes=1
#SBATCH --nodelist=gpu[026-027,068-070,072]
#SBATCH --exclude=gpu071
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run only inside Slurm}"
BASE="/scratch/$USER/tessera-biomass-annual-01"
PY="$HOME/pangaea-bench/.venv/bin/python"
if [[ ! -f "$BASE/environment-ready.txt" ]]; then echo 'Environment not verified' >&2; exit 1; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((8, 0), (9, 0)):
    raise RuntimeError('Expected an A100 or H200 compatible with the siena09 PyTorch build')
torch.manual_seed(234)
x = torch.randn(512, 512, device='cuda', requires_grad=True)
loss = (x @ x).square().mean(); loss.backward(); torch.cuda.synchronize()
if not torch.isfinite(loss) or not torch.isfinite(x.grad).all(): raise RuntimeError('Invalid CUDA forward/backward')
print('PyTorch CUDA forward/backward passed:', torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
PY
printf '%s\n' "$SLURM_JOB_ID" > "$BASE/pytorch-gpu-ready.txt"
