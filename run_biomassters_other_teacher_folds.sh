#!/usr/bin/env bash
# Complete the saved 10% folds for SSL4EO and DOFA using the same views as TerraMind.
set -euo pipefail
ROOT="$HOME/tessera-test"
DATA="$ROOT/data/biomassters_terramind_folds_01"
RUN="$ROOT/data/runs/biomassters_other_teachers_folds_01"
if [[ ! -f "$DATA/ready.json" ]]; then echo 'Missing prepared fold datasets' >&2; exit 1; fi
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
check_resources() {
  local available_kb
  available_kb=$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')
  if (( available_kb < 40 * 1024 * 1024 )); then echo 'Less than 40 GiB free; stopping before next pair of runs' >&2; exit 1; fi
  "$PY" - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 35 * 1024**3:
    raise RuntimeError('CUDA unavailable or less than 35 GiB free; refusing to share a busy GPU')
print('GPU:', torch.cuda.get_device_name(), 'free GiB:', round(torch.cuda.mem_get_info()[0] / 1024**3, 1), flush=True)
PY
}
check_resources
mkdir -p "$RUN/teachers/one_month" "$RUN/teachers/three_month"
for number in 02 03 04 05 06 07 08 09 10; do
  fold="random10_$number"
  for mode in one_month three_month; do
    check_resources
    echo "=== SSL4EO and DOFA teachers: $mode $fold ==="
    bash "$ROOT/run_biomassters_teachers.sh" --other-fold "$mode" "$fold"
    for model in ssl4eo dofa; do
      echo "=== Biomass-bin evaluation: $model $mode $fold ==="
      "$PY" -u "$ROOT/evaluate_biomassters_terramind_folds.py" evaluate "$mode" "$fold" --model "$model"
    done
  done
done
for model in ssl4eo dofa; do
  "$PY" -u "$ROOT/evaluate_biomassters_terramind_folds.py" summarize --model "$model"
done
echo 'All 36 SSL4EO and DOFA teacher folds and bin evaluations completed.'
