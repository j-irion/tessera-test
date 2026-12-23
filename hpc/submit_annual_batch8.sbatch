#!/usr/bin/env bash
#SBATCH --job-name=bio-batch8-submit
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run only inside Slurm}"
ROOT="$HOME/tessera-test"
BASE="/scratch/$USER/tessera-biomass-annual-01"
RUN="$ROOT/data/runs/biomassters_year_teachers_hpc_batch8_01"
if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then echo 'Repository has uncommitted changes' >&2; exit 1; fi
if [[ ! -f "$BASE/smoke-ready.txt" ]]; then echo 'Original annual data and GPU tests are not verified' >&2; exit 1; fi
if [[ -e "$RUN" || -L "$RUN" ]]; then echo 'Batch-8 output exists; refusing to overwrite' >&2; exit 1; fi
lock="$HOME/.tessera-hpc-batch8-submit.lock"
if ! mkdir "$lock"; then echo 'Batch-8 submission lock exists; inspect before retrying' >&2; exit 1; fi
logdir=$(mktemp -d "$HOME/tessera-hpc-batch8-logs-XXXXXXXX")
echo "Log directory: $logdir"; printf 'logdir=%s\n' "$logdir" > "$lock/jobs.txt"
cd "$ROOT"
smoke=$(sbatch --parsable -A cit --output="$logdir/%x-%j.log" "$ROOT/hpc/smoke_annual_batch8.sbatch"); smoke=${smoke%%;*}
echo "smoke=$smoke" | tee -a "$lock/jobs.txt"
for model in ssl4eo dofa; do
  id=$(sbatch --parsable -A cit --kill-on-invalid-dep=yes --job-name="bio-${model}-b8" --dependency="afterok:$smoke" --output="$logdir/%x-%j.log" "$ROOT/hpc/train_annual_batch8.sbatch" "$model"); id=${id%%;*}
  echo "$model=$id" | tee -a "$lock/jobs.txt"
done
echo 'Batch-8 restarts submitted; existing batch-4 jobs are left untouched.'
