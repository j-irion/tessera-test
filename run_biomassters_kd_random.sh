#!/usr/bin/env bash
# One seed, full-data baselines followed by unstratified random subsets.
set -euo pipefail
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$HOME/tessera-test${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
SCRIPT="$HOME/tessera-test/biomassters_kd.py"
"$PY" -u "$SCRIPT" manifests
"$PY" -u "$SCRIPT" train supervised full
for teacher in ssl4eo dofa terramind; do
  "$PY" -u "$SCRIPT" cache "$teacher"
  "$PY" -u "$SCRIPT" train "$teacher" full
done
for budget in random50 random10; do
  "$PY" -u "$SCRIPT" train supervised "$budget"
  for teacher in ssl4eo dofa terramind; do
    "$PY" -u "$SCRIPT" train "$teacher" "$budget"
  done
done
echo 'All full-data and random-subset KD runs completed.'
