#!/usr/bin/env bash
# Wait for the annual CNN queue, then match the published So2Sat teacher recipe.
set -euo pipefail
ROOT="$HOME/tessera-test"
PANGAEA="$HOME/pangaea-bench"
RUN="$ROOT/data/runs/so2sat_terramind_recipe_matched_01"
WORK="$RUN/training"
ANNUAL="$ROOT/data/runs/biomassters_year_cnn_siena_01"
VERIFY="$ROOT/verify_so2sat_terramind_matched.py"
ORIGINAL="$HOME/pangaea-runs/so2sat-terramind-large-nested-n19000/20260916_154634_b7bc23_terramind_large_mso2sat_cls_linear_so2sat_scaling/configs/config.yaml"
DOFA="$HOME/pangaea-archive/siena01/pangaea-runs/dofa-large-mso2sat/20261012_142209_d87643_dofa_large_cls_linear_so2sat_scaling/configs/config.yaml"
SSL4EO="$HOME/pangaea-archive/siena12/pangaea-runs/ssl4eo-vitl-mso2sat/20261012_103659_bea501_ssl4eo_mae_optical_vitl_cls_linear_so2sat_scaling/configs/config.yaml"

if [[ -e "$RUN" || -L "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
mkdir "$RUN"
exec > >(tee -a "$RUN/queue.log") 2>&1
trap 'rc=$?; if (( rc != 0 )); then echo "Queue stopped with exit code $rc; existing results were not overwritten."; fi' EXIT
command -v tmux >/dev/null
ANNUAL_LOG="$ROOT/data/biomassters_year_cnn_siena_01.log"
if ! tmux has-session -t '=biomassters-year-cnn-siena' 2>/dev/null; then
  echo 'The expected annual CNN session is not running; refusing to queue.' >&2
  exit 1
fi
if [[ ! -f "$ANNUAL_LOG" ]] || grep -Fxq 'Both annual CNN teachers and seasonal evaluations completed.' "$ANNUAL_LOG"; then
  echo 'The annual CNN log is missing or already contains a completion marker; refusing to queue.' >&2
  exit 1
fi
printf 'Queued at %s. Waiting for annual CNN training and evaluation.\n' "$(date -Is)"
while tmux has-session -t '=biomassters-year-cnn-siena' 2>/dev/null; do sleep 60; done
if ! grep -Fxq 'Both annual CNN teachers and seasonal evaluations completed.' "$ANNUAL_LOG"; then
  echo 'Annual CNN queue did not report successful completion; refusing to start.' >&2
  exit 1
fi
python3 "$VERIFY" evaluation "$ANNUAL/evaluation/convnext_xl.json"

cd "$PANGAEA"
source .venv/bin/activate
source env.sh
export PYTHONPATH="$PANGAEA${PYTHONPATH:+:$PYTHONPATH}" PANGAEA_DIST_BACKEND=gloo
manifest="${GEO_BENCH_DIR:?}/manifests/mSo2Sat_nested_seed234.json"
weights="$PANGAEA/pretrained_models/TerraMind_v1_large.pt"
test -s "$manifest"
test -s "$weights"
args=(dataset=so2sat_scaling dataset.train_budget=19000 encoder=terramind_large_mso2sat
  decoder=cls_linear preprocessing=cls_resize criterion=cross_entropy task=linear_classification
  finetune=true seed=234 "work_dir=$WORK" batch_size=4 test_batch_size=8 num_workers=8
  test_num_workers=8 optimizer.lr=1e-5 task.trainer.n_epochs=50
  task.trainer.eval_interval=1 task.trainer.ckpt_interval=1)
python pangaea/run.py --config-name=train --cfg job "${args[@]}" > "$RUN/effective_config.yaml"
python "$VERIFY" config "$RUN/effective_config.yaml" "$ORIGINAL" "$DOFA" "$SSL4EO" "$WORK"
sha256sum "$manifest" "$weights" > "$RUN/input_sha256.txt"
echo "Configuration verified. Waiting for at least 35 GiB and 90% free GPU memory."
until python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit(1)
free, total = torch.cuda.mem_get_info()
if free < 35 * 1024**3 or free < 0.9 * total:
    raise SystemExit(1)
print('GPU:', torch.cuda.get_device_name(), 'free GiB:', round(free / 1024**3, 1), flush=True)
PY
do
  echo "GPU unavailable or busy at $(date -Is); retrying in five minutes."
  sleep 300
done
available_kb=$(df -Pk "$RUN" | awk 'NR==2 {print $4}')
if (( available_kb < 220 * 1024 * 1024 )); then
  echo 'Less than 220 GiB free; refusing to start 50 checkpointing epochs.' >&2
  exit 1
fi
mkdir "$WORK"
echo "Starting matched TerraMind teacher at $(date -Is)."
torchrun --standalone --nproc_per_node=1 pangaea/run.py --config-name=train "${args[@]}" |& tee "$RUN/launcher.log"
if ! grep -Fq '[test] ------- Accuracy' "$RUN/launcher.log" || ! find "$WORK" -name checkpoint__best.pth -print -quit | grep -q .; then
  echo 'Training ended without a best checkpoint and test accuracy; inspect the logs.' >&2
  exit 1
fi
echo "Matched TerraMind teacher and test evaluation completed at $(date -Is)."
