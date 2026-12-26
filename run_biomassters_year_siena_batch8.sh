#!/usr/bin/env bash
# Train both annual teachers sequentially on siena09, without touching HPC outputs.
set -euo pipefail
ROOT="$HOME/tessera-test"
PANGAEA="$HOME/pangaea-bench"
RUN="$ROOT/data/runs/biomassters_year_teachers_siena_batch8_01"
DATA="$ROOT/data/biomassters_year_seasons_01/teacher"
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
cd "$PANGAEA"
export PATH="$PANGAEA/.venv/bin:$PATH" PYTHONPATH="$PANGAEA:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BIO_YEAR_BATCH8_ROOT="$RUN"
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
echo '31c5550dd9b29c478869f61180d2d89f72a28a4165e76c75a3c45c591e56a5bc  pretrained_models/B13_vitl16_mae_ep99.pth' | sha256sum --check
echo 'ea9910bc026268ca36c30b76fd1169aeaca9ea51af5eaff840a20f150ea03d49  pretrained_models/DOFA_ViT_large_e100.pth' | sha256sum --check
for model in ssl4eo dofa; do
  check_resources
  echo "=== Real annual batch-8 GPU smoke: $model ==="
  python -u "$ROOT/smoke_biomassters_teachers.py" "$model" --real --year --batch-size 8 --data "$DATA"
done
mkdir "$RUN"
for model in ssl4eo dofa; do
  check_resources
  echo "=== Annual batch-8 teacher: $model ==="
  bash "$ROOT/run_biomassters_teachers.sh" --year-batch8 "$model"
  echo "=== Annual seasonal and biomass-bin evaluation: $model ==="
  python -u "$ROOT/hpc/evaluate_annual_teacher.py" "$model" --run-root "$RUN"
done
echo 'Both annual batch-8 teachers and seasonal evaluations completed.'
