#!/usr/bin/env bash
# Wait for the existing one-seed run; then execute all additional disjoint folds.
set -euo pipefail
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$HOME/tessera-test${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
SCRIPT="$HOME/tessera-test/biomassters_kd.py"
RUN="$HOME/tessera-test/data/runs/biomassters_kd_random_seed234_01"
LOG="$HOME/tessera-test/data/biomassters_kd_random_seed234_01.log"
while tmux has-session -t =biomassters-kd-random 2>/dev/null; do
  echo "$(date -u '+%F %T UTC') Waiting for the original baseline and subset queue"
  sleep 120
done
if ! grep -Fxq 'All full-data and random-subset KD runs completed.' "$LOG"; then
  echo 'Original queue did not complete successfully; refusing to run remaining folds.' >&2
  exit 1
fi
for budget in full random50 random10; do
  for method in supervised ssl4eo dofa terramind; do
    [[ -s "$RUN/students/${method}_${budget}/metrics.json" ]] || { echo "Missing completed $method $budget" >&2; exit 1; }
  done
done
[[ -s "$RUN/replication_plan.json" ]] || { echo 'Missing replication plan' >&2; exit 1; }
for budget in random50_02 random10_{02..10}; do
  for method in supervised ssl4eo dofa terramind; do
    "$PY" -u "$SCRIPT" train "$method" "$budget"
  done
done
echo 'All disjoint 50% and 10% fold experiments completed.'
