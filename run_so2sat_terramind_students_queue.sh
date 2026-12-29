#!/usr/bin/env bash
# Continue the paper's So2Sat student experiments after the matched teacher finishes.
set -euo pipefail
ROOT="$HOME/tessera-test"
PANGAEA="$HOME/pangaea-bench"
RUN="$ROOT/data/runs/so2sat_terramind_students_matched_01"
TEACHER_RUN="$ROOT/data/runs/so2sat_terramind_recipe_matched_01"
TEACHER_WORK="$TEACHER_RUN/training"
RUNNER="$ROOT/run_so2sat_terramind_students.py"
ORIGINAL="$HOME/pangaea-runs/so2sat-terramind-large-nested-n19000/20260916_154634_b7bc23_terramind_large_mso2sat_cls_linear_so2sat_scaling/configs/config.yaml"
DOFA="$HOME/pangaea-archive/siena01/pangaea-runs/dofa-large-mso2sat/20261012_142209_d87643_dofa_large_cls_linear_so2sat_scaling/configs/config.yaml"
SSL4EO="$HOME/pangaea-archive/siena12/pangaea-runs/ssl4eo-vitl-mso2sat/20261012_103659_bea501_ssl4eo_mae_optical_vitl_cls_linear_so2sat_scaling/configs/config.yaml"

if [[ -e "$RUN" || -L "$RUN" ]]; then echo "Refusing to overwrite $RUN" >&2; exit 1; fi
mkdir "$RUN"
exec > >(tee -a "$RUN/queue.log") 2>&1
trap 'rc=$?; if (( rc != 0 )); then echo "Student queue stopped with exit code $rc; existing results were not overwritten."; fi' EXIT
command -v tmux >/dev/null
if ! tmux has-session -t '=so2sat-terramind-matched-01' 2>/dev/null; then
  echo 'The matched-teacher queue is not running; refusing to queue.' >&2
  exit 1
fi
if [[ ! -f "$TEACHER_RUN/queue.log" ]] || grep -Fq 'Matched TerraMind teacher and test evaluation completed at' "$TEACHER_RUN/queue.log"; then
  echo 'The matched-teacher log is missing or already contains a completion marker; refusing to queue.' >&2
  exit 1
fi
python3 "$RUNNER" preflight "$RUN"
inputs=("$ROOT/run_so2sat_terramind_students_queue.sh" "$RUNNER" "$ROOT/so2sat_teacher_analyses.py" "$ROOT/verify_so2sat_terramind_matched.py"
  "$ORIGINAL" "$DOFA" "$SSL4EO" "$PANGAEA/pangaea/terramind_mso2sat_kd.py"
  "$PANGAEA/select_silhouette_subsets.py" "$PANGAEA/select_softlabel_kmeans_prototypes.py"
  "$PANGAEA/run_cs_sp_50pct_siena09.py" "$PANGAEA/pangaea/engine/data_preprocessor.py"
  "$PANGAEA/pangaea/datasets/nested_scaling_dataset.py" "$PANGAEA/pangaea/datasets/geobench/mso2sat.py"
  "$PANGAEA/pangaea/datasets/base.py" "$PANGAEA/pangaea/encoders/terramind_encoder.py"
  "$PANGAEA/pangaea/decoders/base.py" "$PANGAEA/pangaea/decoders/linearclassifier.py" "$PANGAEA/pangaea/decoders/knnclassifier.py"
  "$PANGAEA/pangaea/utils/utils.py" "$PANGAEA/pangaea/utils/schedulers.py" "$PANGAEA/configs/train.yaml"
  "$PANGAEA/configs/dataset/so2sat_scaling.yaml" "$PANGAEA/configs/encoder/terramind_large_mso2sat.yaml"
  "$PANGAEA/configs/preprocessing/cls_resize.yaml" "$PANGAEA/configs/decoder/cls_linear.yaml"
  "$PANGAEA/configs/criterion/cross_entropy.yaml" "$PANGAEA/configs/task/linear_classification.yaml"
  "$PANGAEA/configs/optimizer/adamw.yaml" "$PANGAEA/configs/lr_scheduler/multi_step_lr.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/characterize_pangaea_features.py"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/train.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/dataset/so2sat_scaling.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/encoder/terramind_large_mso2sat.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/preprocessing/cls_resize.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/decoder/cls_linear.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/criterion/cross_entropy.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/task/linear_classification.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/optimizer/adamw.yaml"
  "$HOME/pangaea-archive/siena12/pangaea-bench/configs/lr_scheduler/multi_step_lr.yaml"
  "$HOME/pangaea-runs/kd-t8-full-seed234/mso2sat_full19k_indices.json"
  "$HOME/data/geobench/manifests/mSo2Sat_nested_seed234.json")
for fraction in 50pct 10pct; do
  inputs+=("$HOME/data/geobench/manifests/kd_plan_subsets_seed234/$fraction.json")
  max=9; [[ "$fraction" == 50pct ]] && max=1
  for ((i=0; i<=max; i++)); do
    printf -v fold '%02d' "$i"
    inputs+=("$HOME/data/geobench/manifests/kd_replicate_folds_seed234/$fraction-fold$fold.json")
  done
done
sha256sum "${inputs[@]}" > "$RUN/pinned_inputs.sha256"
printf 'Queued at %s. Waiting for the matched So2Sat TerraMind teacher.\n' "$(date -Is)"
while tmux has-session -t '=so2sat-terramind-matched-01' 2>/dev/null; do sleep 60; done
if ! grep -Fq 'Matched TerraMind teacher and test evaluation completed at' "$TEACHER_RUN/queue.log"; then
  echo 'Matched teacher did not report successful completion; refusing to start students.' >&2
  exit 1
fi
sha256sum --check --status "$RUN/pinned_inputs.sha256"
mapfile -t checkpoints < <(find "$TEACHER_WORK" -name checkpoint__best.pth -type f -print)
if (( ${#checkpoints[@]} != 1 )); then echo 'Expected exactly one matched best checkpoint.' >&2; exit 1; fi
checkpoint="${checkpoints[0]}"
config="$(dirname "$checkpoint")/configs/config.yaml"
cd "$PANGAEA"
source .venv/bin/activate
source env.sh
export PYTHONPATH="$PANGAEA${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$(realpath "${GEO_BENCH_DIR:?}")" != "$(realpath "$HOME/data/geobench")" ]]; then
  echo 'The GeoBench data directory differs from the original run; refusing to proceed.' >&2
  exit 1
fi
python "$ROOT/verify_so2sat_terramind_matched.py" config "$config" "$ORIGINAL" "$DOFA" "$SSL4EO" "$TEACHER_WORK"
python - <<'PY' > "$RUN/runtime_versions.json"
import json, platform
import hydra, numpy, sklearn, timm, torch
print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__, 'cuda_build': torch.version.cuda,
                  'timm': timm.__version__, 'numpy': numpy.__version__, 'sklearn': sklearn.__version__,
                  'hydra': hydra.__version__}, indent=2))
PY
available_kb=$(df -Pk "$RUN" | awk 'NR==2 {print $4}')
if (( available_kb < 15 * 1024 * 1024 )); then echo 'Less than 15 GiB free; refusing to start student runs.' >&2; exit 1; fi
echo "Starting matched-teacher student pipeline at $(date -Is)."
python -u "$RUNNER" run "$RUN" "$checkpoint"
echo "Matched So2Sat student pipeline completed at $(date -Is)."
