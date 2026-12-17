#!/usr/bin/env bash
# Train year-round controls and compare them with all seasonal students.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_year_seasons_01/students"
EVAL="$ROOT/data/runs/biomassters_year_generalist_eval_01"
if [[ ! -f "$RUN/replication_plan.json" || ! -f "$RUN/cache/terramind.json" ]]; then
  echo 'Missing seasonal manifests or full-year TerraMind cache' >&2; exit 1
fi
for path in "$RUN/students/supervised_full" "$RUN/students/terramind_full" "$EVAL"; do
  if [[ -e "$path" ]]; then echo "Refusing to overwrite $path" >&2; exit 1; fi
done
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
for method in supervised terramind; do
  echo "=== Year-round student: $method ==="
  "$PY" -u "$ROOT/run_biomassters_year_students.py" train "$method" year
done
echo '=== Year-round and cross-season evaluation ==='
"$PY" -u "$ROOT/evaluate_biomassters_year_generalist.py"
echo 'Year-round students and cross-season evaluation completed.'
