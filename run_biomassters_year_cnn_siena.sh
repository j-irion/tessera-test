#!/usr/bin/env bash
# Train and evaluate the annual RGB CNN teachers, without touching existing runs.
set -euo pipefail
ROOT="$HOME/tessera-test"
PANGAEA="$HOME/pangaea-bench"
RUN="$ROOT/data/runs/biomassters_year_cnn_siena_01"
DATA="$ROOT/data/biomassters_year_seasons_01/teacher"
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
cd "$PANGAEA"
export PATH="$PANGAEA/.venv/bin:$PATH" PYTHONPATH="$PANGAEA:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BIO_YEAR_CNN_ROOT="$RUN"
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
python -u "$ROOT/hpc/verify_annual_protocol.py"
echo "773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb  $ROOT/data/pretrained_cnn_01/resnet50_a1.safetensors" | sha256sum --check
echo "e4bc40be9fa94477e6c560ad823627e531a81985166920c7062baf1e00649aef  $ROOT/data/pretrained_cnn_01/convnext_xlarge.safetensors" | sha256sum --check
for model in resnet50 convnext_xl; do
  check_resources
  echo "=== Real annual batch-8 GPU smoke: $model ==="
  python -u "$ROOT/smoke_biomassters_teachers.py" "$model" --real --year --batch-size 8 --data "$DATA"
done
mkdir "$RUN"
for model in resnet50 convnext_xl; do
  check_resources
  echo "=== Annual batch-8 CNN teacher: $model ==="
  bash "$ROOT/run_biomassters_teachers.sh" --year-cnn "$model"
  echo "=== Annual CNN seasonal and biomass-bin evaluation: $model ==="
  python -u "$ROOT/hpc/evaluate_annual_teacher.py" "$model" --run-root "$RUN"
done
echo 'Both annual CNN teachers and seasonal evaluations completed.'
