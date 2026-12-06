#!/usr/bin/env bash
set -uo pipefail
shopt -s nullglob
root="$HOME/tessera-test"
cd "$HOME/pangaea-bench" || exit 1
failed=0
for region in south_asia africa australasia europe north_america north_asia south_america; do
  patches=("$root/data/prepared/$region/"*/*.npz)
  if (( ${#patches[@]} == 0 )); then
    echo "No reference patches for $region" >&2
    failed=1
    continue
  fi
  reference=${patches[0]}
  tile=$(basename "$(dirname "$reference")")
  output="$root/data/terramind_composite_pilot/$region/$tile/$(basename "$reference")"
  if [[ -e "$output" ]]; then
    echo "$output already exists, preserving it"
    continue
  fi
  echo "=== $region: $reference ==="
  if ! .venv/bin/python -u "$root/terramind_imagery_pilot.py" --reference "$reference" --output "$output"; then
    echo "Pilot failed for $region" >&2
    failed=1
  fi
done
exit "$failed"
