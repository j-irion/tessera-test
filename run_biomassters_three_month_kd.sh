#!/usr/bin/env bash
# Three full-data teachers, matched spring student subsets, one seed.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_3month_01/students"
[[ -f "$RUN/replication_plan.json" ]] || { echo 'Missing supervised subset manifests' >&2; exit 1; }
if [[ -e "$RUN/cache" ]]; then echo "Refusing to overwrite $RUN/cache" >&2; exit 1; fi
for teacher in ssl4eo dofa terramind; do
  for budget in random10 median90 full; do
    if [[ -e "$RUN/students/${teacher}_${budget}" ]]; then
      echo "Refusing to overwrite $RUN/students/${teacher}_${budget}" >&2; exit 1
    fi
  done
done
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
SCRIPT="$ROOT/run_biomassters_three_month_kd.py"
for teacher in ssl4eo dofa terramind; do
  echo "=== Three-month full-data teacher cache: $teacher ==="
  "$PY" -u "$SCRIPT" cache "$teacher"
done
for budget in random10 median90 full; do
  for teacher in ssl4eo dofa terramind; do
    echo "=== Three-month KD student: $teacher $budget ==="
    "$PY" -u "$SCRIPT" train "$teacher" "$budget"
  done
done
echo 'All nine three-month KD student runs completed.'
