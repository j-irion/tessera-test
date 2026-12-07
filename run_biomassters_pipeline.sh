#!/usr/bin/env bash
# Wait for the verified download, prepare data, then fine-tune the three teachers.
set -euo pipefail
cd "$HOME/tessera-test"
log=data/biomassters_download.log
if [[ ! -f "$log" ]]; then
  echo "BioMassters download log not found; refusing to start." >&2
  exit 1
fi
while tmux has-session -t biomassters-download 2>/dev/null; do
  echo "Waiting for BioMassters archive download and checksums..."
  sleep 30
done
if ! grep -Fq 'All BioMassters archives verified in ' "$log"; then
  echo "Download did not finish successfully. Preserve files, inspect log, and resume download." >&2
  exit 1
fi
if [[ ! -f data/biomassters_tools_01/7za ]]; then
  echo "7-Zip is missing; cannot extract split archives." >&2
  exit 1
fi
.venv-v11/bin/python -u prepare_biomassters_data.py --7zip "$PWD/data/biomassters_tools_01/7za"
bash run_biomassters_teachers.sh
