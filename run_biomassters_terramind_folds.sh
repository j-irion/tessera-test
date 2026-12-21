#!/usr/bin/env bash
# Complete the nine remaining saved 10% TerraMind teacher folds in both temporal settings.
set -euo pipefail
ROOT="$HOME/tessera-test"
DATA="$ROOT/data/biomassters_terramind_folds_01"
RUN="$ROOT/data/runs/biomassters_terramind_folds_01"
if [[ ! -f "$DATA/ready.json" ]]; then echo 'Missing prepared fold datasets' >&2; exit 1; fi
if [[ -e "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
"$PY" - <<'PY'
import shutil, torch
free = shutil.disk_usage(str(__import__('pathlib').Path.home() / 'tessera-test')).free
if free < 200 * 1024**3: raise RuntimeError(f'Less than 200 GiB free for 18 teacher runs: {free}')
if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 1024**3:
    raise RuntimeError('CUDA unavailable or less than 10 GiB free')
PY
mkdir -p "$RUN/teachers/one_month" "$RUN/teachers/three_month"
for number in 02 03 04 05 06 07 08 09 10; do
  fold="random10_$number"
  for mode in one_month three_month; do
    available_kb=$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')
    if (( available_kb < 20 * 1024 * 1024 )); then echo 'Less than 20 GiB free; stopping before next run' >&2; exit 1; fi
    echo "=== TerraMind teacher: $mode $fold ==="
    bash "$ROOT/run_biomassters_teachers.sh" --terramind-fold "$mode" "$fold"
    echo "=== Biomass-bin evaluation: $mode $fold ==="
    "$PY" -u "$ROOT/evaluate_biomassters_terramind_folds.py" evaluate "$mode" "$fold"
  done
done
"$PY" -u "$ROOT/evaluate_biomassters_terramind_folds.py" summarize
echo 'All 18 TerraMind teacher folds and bin evaluations completed.'
