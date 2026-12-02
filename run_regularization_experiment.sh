#!/usr/bin/env bash
set -euo pipefail

reference=data/runs/tessera_v11_unet_02
for input in tessera enmap alphaearth; do
  if [[ -e "data/runs/${input}_regularized_01" ]]; then
    echo "Refusing to overwrite data/runs/${input}_regularized_01" >&2
    exit 1
  fi
done

for input in tessera enmap alphaearth; do
  extra=()
  if [[ "$input" == enmap ]]; then
    extra=(--reference-run "$reference" --enmap-data data/enmap)
  elif [[ "$input" == alphaearth ]]; then
    extra=(--reference-run "$reference" --embedding-data data/alphaearth_prepared)
  fi
  echo "Starting $input regularization experiment"
  .venv-v11/bin/python -u train_hybiomass.py --input "$input" \
    --data data/prepared --run "data/runs/${input}_regularized_01" \
    --epochs 80 --batch-size 4 --workers 6 --regularized --validation-only "${extra[@]}"
done
