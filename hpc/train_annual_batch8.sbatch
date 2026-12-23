#!/usr/bin/env bash
#SBATCH --job-name=bio-batch8
#SBATCH --partition=gpu,h200_short
#SBATCH --nodes=1
#SBATCH --nodelist=gpu[022-024,068-070,072]
#SBATCH --exclude=gpu071
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=256G
#SBATCH --time=4-00:00:00
set -Eeuo pipefail
: "${SLURM_JOB_ID:?Run only inside Slurm}"
model=${1:?Specify ssl4eo or dofa}
if [[ "$model" != ssl4eo && "$model" != dofa ]]; then echo 'Invalid teacher' >&2; exit 1; fi
ROOT="$HOME/tessera-test"
PANGAEA="$HOME/pangaea-bench"
SOURCE="$ROOT/data/biomassters_year_seasons_01/teacher"
RUN="$ROOT/data/runs/biomassters_year_teachers_hpc_batch8_01"
if [[ -e "$RUN/$model" || -L "$RUN/$model" ]]; then echo 'Batch-8 output exists; refusing to overwrite' >&2; exit 1; fi
cd "$PANGAEA"
export PATH="$PANGAEA/.venv/bin:$PATH" PYTHONPATH="$PANGAEA:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((8, 0), (9, 0)):
    raise RuntimeError('Expected an A100 or H200 compatible with the siena09 PyTorch build')
print('Device:', torch.cuda.get_device_name(), 'capability:', torch.cuda.get_device_capability(), flush=True)
PY
python -u "$ROOT/hpc/verify_annual_protocol.py"
case "$model" in
  ssl4eo) echo '31c5550dd9b29c478869f61180d2d89f72a28a4165e76c75a3c45c591e56a5bc  pretrained_models/B13_vitl16_mae_ep99.pth' | sha256sum --check ;;
  dofa) echo 'ea9910bc026268ca36c30b76fd1169aeaca9ea51af5eaff840a20f150ea03d49  pretrained_models/DOFA_ViT_large_e100.pth' | sha256sum --check ;;
esac
if [[ $(stat -f -c %T /tmp) != tmpfs ]]; then echo '/tmp is not node-local tmpfs; refusing staging' >&2; exit 1; fi
available_kb=$(df -Pk /tmp | awk 'NR==2 {print $4}')
if (( available_kb < 150 * 1024 * 1024 )); then echo 'Less than 150 GiB free in node-local tmpfs' >&2; exit 1; fi
stage=$(mktemp -d "/tmp/tessera-${USER}-${SLURM_JOB_ID}-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'Staging the identical annual train/validation images to node-local RAM: %s\n' "$stage"
mkdir "$stage/train_features" "$stage/train_agbm"
rsync -aL --no-inc-recursive --info=progress2 "$SOURCE/train_features/" "$stage/train_features/"
rsync -aL --no-inc-recursive --info=progress2 "$SOURCE/train_agbm/" "$stage/train_agbm/"
for name in ready.json train_Data_list.csv val_Data_list.csv test_Data_list.csv; do cp "$SOURCE/$name" "$stage/$name"; cmp "$SOURCE/$name" "$stage/$name"; done
ln -s "$(readlink -f "$SOURCE/test_features")" "$stage/test_features"
ln -s "$(readlink -f "$SOURCE/test_agbm")" "$stage/test_agbm"
for name in train_features train_agbm; do
  src_count=$(find -L "$SOURCE/$name" -maxdepth 1 -type f | wc -l)
  dst_count=$(find "$stage/$name" -maxdepth 1 -type f | wc -l)
  if [[ "$src_count" -ne "$dst_count" || "$src_count" -eq 0 ]]; then echo "Staged file count differs: $name" >&2; exit 1; fi
done
printf 'Staging complete; beginning %s training with batch size 8.\n' "$model"
mkdir -p "$RUN"
export BIO_YEAR_DATA="$stage"
bash "$ROOT/run_biomassters_teachers.sh" --year-batch8 "$model"
python -u "$ROOT/hpc/evaluate_annual_teacher.py" "$model" --run-root "$RUN"
echo "Annual batch-8 $model teacher and seasonal bin evaluation completed."
