#!/usr/bin/env bash
# Season-balanced annual sample, spring-matched training budget and validation.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_year_matched_01"
EVAL="$ROOT/data/runs/biomassters_year_matched_eval_01"
if [[ ! -f "$RUN/replication_plan.json" || ! -f "$RUN/selection.json" || ! -f "$RUN/cache/terramind.json" ]]; then
  echo 'Missing matched selection or annual TerraMind cache' >&2; exit 1
fi
for path in "$RUN/students/supervised_matched_year" "$RUN/students/terramind_matched_year" "$EVAL"; do
  if [[ -e "$path" ]]; then echo "Refusing to overwrite $path" >&2; exit 1; fi
done
cd "$HOME/pangaea-bench"
export PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
for method in supervised terramind; do
  echo "=== Matched-budget year-round student: $method ==="
  "$PY" -u "$ROOT/run_biomassters_year_matched.py" "$method"
done
echo '=== Primary spring and secondary seasonal evaluation ==='
"$PY" -u "$ROOT/evaluate_biomassters_year_matched.py"
echo 'Matched-budget students and seasonal evaluation completed.'
