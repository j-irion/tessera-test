#!/usr/bin/env bash
#SBATCH --job-name=bio-submit
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run only inside Slurm}"
ROOT="$HOME/tessera-test"
BASE="/scratch/$USER/tessera-biomass-annual-01"
if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then echo 'Repository has uncommitted changes' >&2; exit 1; fi
for path in "$BASE" "$HOME/pangaea-bench" "$ROOT/data"; do
  if [[ -e "$path" || -L "$path" ]]; then echo "Existing path: $path; refusing to overwrite" >&2; exit 1; fi
done
available_kb=$(df -Pk /scratch | awk 'NR==2 {print $4}')
if (( available_kb < 450 * 1024 * 1024 )); then echo 'Less than 450 GiB free on scratch' >&2; exit 1; fi
lock="$HOME/.tessera-hpc-annual-submit.lock"
if ! mkdir "$lock"; then echo 'Submission lock exists; inspect before retrying' >&2; exit 1; fi
logdir=$(mktemp -d "$HOME/tessera-hpc-annual-logs-XXXXXXXX")
echo "Log directory: $logdir"; printf 'logdir=%s\n' "$logdir" > "$lock/jobs.txt"
cd "$ROOT"
env_job=$(sbatch --parsable -A cit --output="$logdir/%x-%j.log" "$ROOT/hpc/bootstrap_environment.sbatch"); env_job=${env_job%%;*}
echo "environment=$env_job" | tee -a "$lock/jobs.txt"
data_job=$(sbatch --parsable -A cit --kill-on-invalid-dep=yes --dependency="afterok:$env_job" --output="$logdir/%x-%j.log" "$ROOT/hpc/prepare_annual_data.sbatch"); data_job=${data_job%%;*}
echo "data=$data_job" | tee -a "$lock/jobs.txt"
gpu_job=$(sbatch --parsable -A cit --kill-on-invalid-dep=yes --dependency="afterok:$env_job" --output="$logdir/%x-%j.log" "$ROOT/hpc/probe_pytorch_gpu.sbatch"); gpu_job=${gpu_job%%;*}
echo "pytorch_gpu=$gpu_job" | tee -a "$lock/jobs.txt"
smoke_job=$(sbatch --parsable -A cit --kill-on-invalid-dep=yes --dependency="afterok:$data_job:$gpu_job" --output="$logdir/%x-%j.log" "$ROOT/hpc/smoke_annual_teachers.sbatch"); smoke_job=${smoke_job%%;*}
echo "smoke=$smoke_job" | tee -a "$lock/jobs.txt"
for model in ssl4eo dofa; do
  id=$(sbatch --parsable -A cit --kill-on-invalid-dep=yes --job-name="bio-$model" --dependency="afterok:$smoke_job" --output="$logdir/%x-%j.log" "$ROOT/hpc/train_annual_teacher.sbatch" "$model"); id=${id%%;*}
  echo "$model=$id" | tee -a "$lock/jobs.txt"
done
echo 'Submitted environment, data, PyTorch GPU probe, model smoke and two teacher jobs with afterok dependencies.'
