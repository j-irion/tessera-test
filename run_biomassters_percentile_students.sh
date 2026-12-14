#!/usr/bin/env bash
# Three spring months, two label-based percentile subsets, matched student protocols.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_3month_percentile_students_01"
[[ -f "$RUN/replication_plan.json" && -d "$RUN/cache" ]] || { echo 'Missing prepared subsets or teacher caches' >&2; exit 1; }
if [[ -e "$ROOT/data/runs/biomassters_3month_percentile_bins_01" || -e "$ROOT/data/biomassters_3month_percentile_bins.log" ]]; then
  echo 'Refusing to overwrite percentile bin evaluation' >&2; exit 1
fi
for budget in p75_145 p95_268; do
  for method in supervised ssl4eo dofa terramind; do
    if [[ -e "$RUN/students/${method}_${budget}" ]]; then
      echo "Refusing to overwrite $RUN/students/${method}_${budget}" >&2; exit 1
    fi
  done
done
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BIOMASSTERS_KD_RUN="$RUN"
PY="$PWD/.venv/bin/python"
for budget in p75_145 p95_268; do
  echo "=== Three-month supervised student: $budget ==="
  "$PY" -u "$ROOT/run_biomassters_three_month_student.py" "$budget"
done
for budget in p75_145 p95_268; do
  for teacher in ssl4eo dofa terramind; do
    echo "=== Three-month KD student: $teacher $budget ==="
    "$PY" -u "$ROOT/run_biomassters_three_month_kd.py" train "$teacher" "$budget"
  done
done
echo 'All eight percentile-selected students completed; evaluating biomass bins.'
"$PY" -u "$ROOT/evaluate_biomassters_percentile_students_bins.py" 2>&1 | tee "$ROOT/data/biomassters_3month_percentile_bins.log"
echo 'Percentile-selected student runs and bin evaluation completed.'
