#!/usr/bin/env bash
# Compare one-month and annual teachers using the established 30-pass dropout method.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_temporal_mc_dropout_01"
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
for scope in one_month annual_march; do
  for model in ssl4eo dofa terramind; do
    echo "=== MC dropout 16-chip pilot: $scope full $model ==="
    nice -n 19 ionice -c 3 python -u "$ROOT/evaluate_biomassters_spring_mc_dropout.py" "$model" full --scope "$scope" --pilot
  done
done
echo '=== MC dropout 16-observation pilot: annual_year full dofa ==='
nice -n 19 ionice -c 3 python -u "$ROOT/evaluate_biomassters_spring_mc_dropout.py" dofa full --scope annual_year --pilot
for budget in full random10; do
  for model in ssl4eo dofa terramind; do
    check_gpu
    echo "=== MC dropout: one_month $budget $model ==="
    nice -n 19 ionice -c 3 python -u "$ROOT/evaluate_biomassters_spring_mc_dropout.py" "$model" "$budget" --scope one_month
  done
done
for scope in annual_march annual_year; do
  for model in ssl4eo dofa terramind; do
    check_gpu
    echo "=== MC dropout: $scope full $model ==="
    nice -n 19 ionice -c 3 python -u "$ROOT/evaluate_biomassters_spring_mc_dropout.py" "$model" full --scope "$scope"
  done
done
echo 'All temporal teacher MC-dropout evaluations completed.'
