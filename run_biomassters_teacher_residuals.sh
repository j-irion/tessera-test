#!/usr/bin/env bash
# Evaluate saved teachers; by default wait for the active annual training queue.
set -euo pipefail
concurrent=0
if [[ $# -eq 1 && "$1" == "--concurrent" ]]; then concurrent=1
elif [[ $# -ne 0 ]]; then echo "Usage: $0 [--concurrent]" >&2; exit 2
fi
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_teacher_residuals_01"
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
cd "$HOME/pangaea-bench"
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ "$concurrent" == 0 ]]; then
  while tmux has-session -t biomassters-year-siena-b8 2>/dev/null; do
    echo "$(date -Is) Waiting for annual teacher training and evaluation to finish."
    sleep 120
  done
fi
extra=(); min_free=40
if [[ "$concurrent" == 1 ]]; then
  extra=(--concurrent); min_free=28
  echo 'Concurrent mode: batch 2, one loader worker and 20% per-process GPU-memory cap; training can slow down.'
fi
wait_for_gpu() {
  while ! python - "$min_free" <<'PY'
import sys, torch
if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < int(sys.argv[1]) * 1024**3: raise SystemExit(1)
print('GPU:', torch.cuda.get_device_name(), 'free GiB:', round(torch.cuda.mem_get_info()[0] / 1024**3, 1), flush=True)
PY
  do
    echo "$(date -Is) GPU busy or unavailable; waiting without starting evaluation."
    sleep 120
  done
}
wait_for_gpu
mkdir "$RUN"
for budget in full random10; do
  for model in ssl4eo dofa terramind resnet50 convnext_xl; do
    wait_for_gpu
    echo "=== Residuals: spring $budget $model ==="
    nice -n 19 ionice -c 3 python -u "$ROOT/evaluate_biomassters_teacher_residuals.py" spring "$model" "$budget" "${extra[@]}"
  done
done
python -u "$ROOT/plot_biomassters_teacher_residuals.py" spring
for model in terramind ssl4eo dofa; do
  if [[ "$model" == dofa && ! -f "$ROOT/data/runs/biomassters_year_teachers_siena_batch8_01/evaluation/dofa.json" ]]; then
    echo 'Annual DOFA has no completed evaluation; omitting it rather than using a partial run.'
    continue
  fi
  wait_for_gpu
  echo "=== Residuals: annual full $model ==="
  nice -n 19 ionice -c 3 python -u "$ROOT/evaluate_biomassters_teacher_residuals.py" annual "$model" full "${extra[@]}"
done
python -u "$ROOT/plot_biomassters_teacher_residuals.py" annual
echo 'All available spring and annual teacher residual evaluations completed.'
