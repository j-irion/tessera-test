#!/usr/bin/env bash
# Wait for the matched-budget queue, then run the saved 50% spring folds.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_3month_50pct_students_01"
EVAL="$ROOT/data/runs/biomassters_3month_50pct_bins_01"
if [[ ! -f "$RUN/replication_plan.json" || ! -d "$RUN/cache" ]]; then
  echo 'Missing prepared spring folds or teacher caches' >&2; exit 1
fi
if [[ -e "$RUN/students" || -e "$EVAL" ]]; then
  echo 'Refusing to overwrite 50% student or bin results' >&2; exit 1
fi
echo 'Waiting for the matched-budget experiment and its evaluation.'
while tmux has-session -t =biomassters-year-matched 2>/dev/null; do sleep 60; done
if ! grep -Fxq 'Matched-budget students and seasonal evaluation completed.' "$ROOT/data/biomassters_year_matched.log"; then
  echo 'Matched-budget experiment did not complete; 50% queue skipped.' >&2; exit 1
fi
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
for budget in random50 random50_02; do
  for method in supervised ssl4eo dofa terramind; do
    echo "=== Three-month 50% student: $method $budget ==="
    "$PY" -u "$ROOT/run_biomassters_3month_50pct.py" train "$method" "$budget"
  done
done
echo 'All spring 50% students completed; evaluating biomass bins.'
"$PY" -u "$ROOT/evaluate_biomassters_3month_50pct.py"
echo 'Spring 50% student runs and bin evaluation completed.'
