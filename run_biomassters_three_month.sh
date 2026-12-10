#!/usr/bin/env bash
# Three months as separate examples; fixed March-only evaluation.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUNS="$ROOT/data/runs/biomassters_3month_01"
DATA="$ROOT/data/biomassters_3month_01"
if [[ -e "$RUNS" ]]; then echo "Refusing to overwrite $RUNS" >&2; exit 1; fi
for budget in full random10 median90; do
  [[ -f "$DATA/$budget/ready.json" ]] || { echo "Missing prepared dataset: $budget" >&2; exit 1; }
done
mkdir -p "$RUNS/teachers"
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
"$PY" -u "$ROOT/run_biomassters_three_month_student.py" prepare
for budget in median90 random10; do
  echo "=== Three-month supervised student: $budget ==="
  "$PY" -u "$ROOT/run_biomassters_three_month_student.py" "$budget"
done
for budget in median90 random10; do
  echo "=== Three-month teachers: $budget ==="
  bash "$ROOT/run_biomassters_teachers.sh" --three-month "$budget"
done
echo '=== Three-month supervised student: full ==='
"$PY" -u "$ROOT/run_biomassters_three_month_student.py" full
echo '=== Three-month teachers: full ==='
bash "$ROOT/run_biomassters_teachers.sh" --three-month full
echo 'Three-month supervised students and teachers completed.'
