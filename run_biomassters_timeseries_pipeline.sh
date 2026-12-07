#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/tessera-test"
if [[ ! -f data/biomassters_timeseries_prepare.log ]]; then
  echo "Time-series preparation has not started." >&2
  exit 1
fi
while tmux has-session -t biomassters-timeseries-prepare 2>/dev/null; do
  echo "Waiting for BioMassters time-series preparation..."
  sleep 30
done
if [[ ! -f data/biomassters_timeseries_01/ready.json ]]; then
  echo "Preparation failed or did not finish; preserving all files and stopping." >&2
  exit 1
fi
bash run_biomassters_timeseries_teachers.sh
