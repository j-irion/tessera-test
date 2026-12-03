#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

for input in tessera enmap alphaearth; do
  if [[ -e "data/runs/${input}_north_america_holdout_01" ]]; then
    echo "Refusing to overwrite ${input} holdout run" >&2
    exit 1
  fi
done
if [[ -e data/runs/north_america_holdout_common_mask.json ]]; then
  echo "Refusing to overwrite holdout comparison" >&2
  exit 1
fi

reference=data/runs/tessera_north_america_holdout_01
for input in tessera enmap alphaearth; do
  extra=()
  if [[ "$input" == enmap ]]; then
    extra=(--reference-run "$reference" --enmap-data data/enmap)
  elif [[ "$input" == alphaearth ]]; then
    extra=(--reference-run "$reference" --embedding-data data/alphaearth_prepared)
  fi
  echo "Starting $input North America holdout"
  .venv-v11/bin/python -u train_hybiomass.py --input "$input" \
    --data data/prepared --run "data/runs/${input}_north_america_holdout_01" \
    --holdout-region north_america --epochs 80 --batch-size 4 --workers 6 --regularized "${extra[@]}"
done
.venv-v11/bin/python -u evaluate_common_models.py --geographic
