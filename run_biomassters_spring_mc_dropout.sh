#!/usr/bin/env bash
# Head-only MC dropout on the existing spring teachers; never overwrite results.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_spring_mc_dropout_01"
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
cd "$HOME/pangaea-bench"
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if tmux has-session -t biomassters-year-siena-b8 2>/dev/null; then
  echo 'Annual training is active; refusing to run concurrently.' >&2; exit 1
fi
check_gpu() {
  python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 35 * 1024**3:
    raise RuntimeError('CUDA unavailable or less than 35 GiB free')
print('GPU:', torch.cuda.get_device_name(), 'free GiB:', round(torch.cuda.mem_get_info()[0] / 1024**3, 1), flush=True)
PY
}
check_gpu
for model in ssl4eo dofa terramind resnet50 convnext_xl; do
  echo "=== MC dropout 16-chip pilot: $model ==="
  nice -n 19 ionice -c 3 python -u "$ROOT/evaluate_biomassters_spring_mc_dropout.py" "$model" full --pilot
done
for budget in full random10; do
  for model in ssl4eo dofa terramind resnet50 convnext_xl; do
    check_gpu
    echo "=== MC dropout 30-pass test: $budget $model ==="
    nice -n 19 ionice -c 3 python -u "$ROOT/evaluate_biomassters_spring_mc_dropout.py" "$model" "$budget"
  done
done
echo 'All spring teacher MC-dropout evaluations completed.'
