#!/usr/bin/env bash
# Train and distil the two RGB CNN teachers on the existing spring splits.
set -euo pipefail
ROOT="$HOME/tessera-test"
RUN="$ROOT/data/runs/biomassters_spring_cnn_01"
OLD="$ROOT/data/runs/biomassters_3month_01/students"
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
if [[ -e "$ROOT/data/pretrained_cnn_01" || -L "$ROOT/data/pretrained_cnn_01" ]]; then echo 'CNN pretrained directory already exists; refusing to overwrite' >&2; exit 1; fi
cd "$HOME/pangaea-bench"
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BIOMASSTERS_KD_RUN="$RUN/students" BIOMASSTERS_KD_TEACHERS="$RUN/teachers/full"
check_resources() {
  local available_kb
  available_kb=$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')
  if (( available_kb < 40 * 1024 * 1024 )); then echo 'Less than 40 GiB free; stopping before next run' >&2; exit 1; fi
  python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 35 * 1024**3:
    raise RuntimeError('CUDA unavailable or less than 35 GiB free; refusing to share a busy GPU')
print('GPU:', torch.cuda.get_device_name(), 'free GiB:', round(torch.cuda.mem_get_info()[0] / 1024**3, 1), flush=True)
PY
}
check_resources
python - "$ROOT" "$OLD" <<'PY'
import hashlib,json,sys
from pathlib import Path
root,old=map(Path,sys.argv[1:]); plan=json.loads((old/'replication_plan.json').read_text())
for budget,expected in (('full',6531),('random10',653)):
    raw=(old/f'{budget}.json').read_bytes(); manifest=json.loads(raw); ids=manifest['chip_ids']
    ready=json.loads((root/'data/biomassters_3month_01'/budget/'ready.json').read_text())
    if (manifest['seed']!=234 or len(ids)!=expected or hashlib.sha256(raw).hexdigest()!=plan['subsets'][budget]['manifest_sha256']
        or hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=ready['training_ids_sha256']
        or ready['training_months']!=[6,7,8] or ready['evaluation_month']!=6 or ready['training_observations']!=3*expected):
        raise ValueError(f'Unexpected spring {budget} training data')
print('Matched the existing spring full/random10 manifests, seed and observation counts.',flush=True)
PY
bash "$ROOT/download_biomassters_cnn_weights.sh"
for model in resnet50 convnext_xl; do
  check_resources
  echo "=== Real spring GPU smoke: $model ==="
  python -u "$ROOT/smoke_biomassters_teachers.py" "$model" --real --three-month --data "$ROOT/data/biomassters_3month_01/full"
done
mkdir -p "$RUN/teachers/full" "$RUN/teachers/random10" "$RUN/students"
cp -n "$OLD/full.json" "$OLD/random10.json" "$OLD/replication_plan.json" "$RUN/students/"
for model in resnet50 convnext_xl; do
  for budget in full random10; do
    check_resources
    echo "=== CNN teacher: $model $budget ==="
    bash "$ROOT/run_biomassters_teachers.sh" --spring-cnn "$model" "$budget"
    echo "=== CNN teacher bins: $model $budget ==="
    python -u "$ROOT/evaluate_biomassters_spring_cnn.py" teacher "$model" "$budget"
  done
  check_resources
  echo "=== CNN full-teacher prediction cache: $model ==="
  python -u "$ROOT/run_biomassters_three_month_kd.py" cache "$model"
  for budget in full random10; do
    check_resources
    echo "=== CNN teacher-only KD: $model $budget ==="
    python -u "$ROOT/run_biomassters_three_month_kd.py" train "$model" "$budget"
    echo "=== CNN KD student bins: $model $budget ==="
    python -u "$ROOT/evaluate_biomassters_spring_cnn.py" student "$model" "$budget"
  done
done
echo 'All spring CNN teacher and student experiments completed.'
