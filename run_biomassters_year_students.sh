#!/usr/bin/env bash
# Wait for the annual TerraMind teacher, then train matched seasonal students.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_year_seasons_01"
if [[ -e "$RUN/students" || -e "$ROOT/data/runs/biomassters_year_seasons_eval_01" ]]; then
  echo 'Refusing to overwrite seasonal student or evaluation results' >&2; exit 1
fi
echo 'Waiting for annual TerraMind teacher.'
while tmux has-session -t =biomassters-year-teacher 2>/dev/null; do sleep 60; done
LOG="$RUN/teacher/terramind/launcher.log"
if [[ ! -f "$LOG" ]] || ! grep -FA4 '[test] ------- MSE and RMSE --------' "$LOG" | grep -Eq 'RMSE[[:space:]]+[0-9]'; then
  echo 'Annual teacher did not complete test evaluation; seasonal training skipped.' >&2; exit 1
fi
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
SCRIPT="$ROOT/run_biomassters_year_students.py"
"$PY" -u "$SCRIPT" prepare
"$PY" -u "$SCRIPT" cache
for season in winter spring summer autumn; do
  for method in supervised terramind; do
    echo "=== Seasonal student: $season $method ==="
    "$PY" -u "$SCRIPT" train "$method" "$season"
  done
done
echo 'All seasonal students completed; evaluating annual teacher and students.'
"$PY" -u "$ROOT/evaluate_biomassters_year_seasons.py"
echo 'Annual teacher and seasonal student experiments completed.'
