#!/usr/bin/env bash
# Paper teacher settings, adapted explicitly to dense spatial regression.
set -euo pipefail

PANGAEA="$HOME/pangaea-bench"
DATA="$HOME/tessera-test/data/biomassters_paper_01"
RUNS="$HOME/tessera-test/data/runs/biomassters_paper_teachers_01"
SSL_SOURCE=""
REGULARIZED=0
THREE_MONTH=0
YEAR=0
YEAR_MODEL=""
YEAR_BATCH8=0
TERRAMIND_ONLY=0
OTHER_FOLDS=0
CNN_MODEL=""
BATCH4_MODEL=""
# One isolated rerun: --batch4 MODEL one_month|three_month|year SUBSET NEW_RUN_ROOT
# TerraMind subsets: one_month original|full|random10|median90|random10_02..10;
# three_month full|random10|median90|random10_02..10; year full.
# ssl4eo, dofa, resnet50, convnext_xl: year full only. The root must not exist.
if [[ $# -eq 5 && "$1" == "--batch4" ]]; then
  BATCH4_MODEL=$2
  mode=$3
  subset=$4
  RUNS=$5
  if [[ "$RUNS" != /* || "$RUNS" == */ || -e "$RUNS" || -L "$RUNS" ]]; then
    echo "Batch4 run root must be a new absolute path without a trailing slash: $RUNS" >&2; exit 2
  fi
  case "$BATCH4_MODEL:$mode:$subset" in
    terramind:one_month:original) ;;
    terramind:one_month:full) REGULARIZED=1 ;;
    terramind:one_month:random10) REGULARIZED=1; DATA="$HOME/tessera-test/data/biomassters_random10_teacher_train_01" ;;
    terramind:one_month:median90) REGULARIZED=1; DATA="$HOME/tessera-test/data/biomassters_median90_train_01" ;;
    terramind:three_month:full|terramind:three_month:random10|terramind:three_month:median90)
      REGULARIZED=1; THREE_MONTH=1; DATA="$HOME/tessera-test/data/biomassters_3month_01/$subset" ;;
    terramind:year:full|ssl4eo:year:full|dofa:year:full|resnet50:year:full|convnext_xl:year:full)
      REGULARIZED=1; YEAR=1; DATA="$HOME/tessera-test/data/biomassters_year_seasons_01/teacher"
      case "$BATCH4_MODEL" in ssl4eo|dofa) YEAR_MODEL=$BATCH4_MODEL ;; resnet50|convnext_xl) CNN_MODEL=$BATCH4_MODEL ;; esac ;;
    *)
      if [[ "$BATCH4_MODEL" == terramind && ( "$mode" == one_month || "$mode" == three_month ) && "$subset" =~ ^random10_(0[2-9]|10)$ ]]; then
        REGULARIZED=1; [[ "$mode" == three_month ]] && THREE_MONTH=1
        DATA="$HOME/tessera-test/data/biomassters_terramind_folds_01/$mode/$subset"
      else
        echo "Invalid batch4 model, mode or subset" >&2; exit 2
      fi ;;
  esac
  [[ "$BATCH4_MODEL" == terramind ]] && TERRAMIND_ONLY=1
elif [[ $# -eq 1 && "$1" == "--regularized" ]]; then
  REGULARIZED=1
  RUNS="$HOME/tessera-test/data/runs/biomassters_singlemonth_regularized_01"
elif [[ $# -eq 1 && "$1" == "--median90" ]]; then
  REGULARIZED=1
  DATA="$HOME/tessera-test/data/biomassters_median90_train_01"
  RUNS="$HOME/tessera-test/data/runs/biomassters_median90_teachers_01"
elif [[ $# -eq 1 && "$1" == "--random10" ]]; then
  REGULARIZED=1
  DATA="$HOME/tessera-test/data/biomassters_random10_teacher_train_01"
  RUNS="$HOME/tessera-test/data/runs/biomassters_random10_teachers_01"
elif [[ $# -eq 2 && "$1" == "--three-month" && ( "$2" == "full" || "$2" == "random10" || "$2" == "median90" ) ]]; then
  REGULARIZED=1
  THREE_MONTH=1
  DATA="$HOME/tessera-test/data/biomassters_3month_01/$2"
  RUNS="$HOME/tessera-test/data/runs/biomassters_3month_01/teachers/$2"
elif [[ $# -eq 3 && "$1" == "--spring-cnn" && ( "$2" == "convnext_xl" || "$2" == "resnet50" ) && ( "$3" == "full" || "$3" == "random10" ) ]]; then
  REGULARIZED=1
  THREE_MONTH=1
  CNN_MODEL=$2
  DATA="$HOME/tessera-test/data/biomassters_3month_01/$3"
  RUNS="$HOME/tessera-test/data/runs/biomassters_spring_cnn_01/teachers/$3/$2"
elif [[ $# -eq 3 && "$1" == "--terramind-fold" && ( "$2" == "one_month" || "$2" == "three_month" ) && "$3" =~ ^random10_(0[2-9]|10)$ ]]; then
  REGULARIZED=1
  TERRAMIND_ONLY=1
  [[ "$2" == "three_month" ]] && THREE_MONTH=1
  DATA="$HOME/tessera-test/data/biomassters_terramind_folds_01/$2/$3"
  RUNS="$HOME/tessera-test/data/runs/biomassters_terramind_folds_01/teachers/$2/$3"
elif [[ $# -eq 3 && "$1" == "--other-fold" && ( "$2" == "one_month" || "$2" == "three_month" ) && "$3" =~ ^random10_(0[2-9]|10)$ ]]; then
  REGULARIZED=1
  OTHER_FOLDS=1
  [[ "$2" == "three_month" ]] && THREE_MONTH=1
  DATA="$HOME/tessera-test/data/biomassters_terramind_folds_01/$2/$3"
  RUNS="$HOME/tessera-test/data/runs/biomassters_other_teachers_folds_01/teachers/$2/$3"
elif [[ $# -eq 1 && "$1" == "--year" ]]; then
  REGULARIZED=1
  YEAR=1
  DATA="$HOME/tessera-test/data/biomassters_year_seasons_01/teacher"
  RUNS="$HOME/tessera-test/data/runs/biomassters_year_seasons_01/teacher"
elif [[ $# -eq 2 && "$1" == "--year-cnn" && ( "$2" == "resnet50" || "$2" == "convnext_xl" ) ]]; then
  REGULARIZED=1
  YEAR=1
  YEAR_BATCH8=1
  CNN_MODEL=$2
  DATA="$HOME/tessera-test/data/biomassters_year_seasons_01/teacher"
  RUNS="${BIO_YEAR_CNN_ROOT:-$HOME/tessera-test/data/runs/biomassters_year_cnn_01}/$2"
elif [[ $# -eq 2 && ( "$1" == "--year-model" || "$1" == "--year-batch8" ) && ( "$2" == "ssl4eo" || "$2" == "dofa" ) ]]; then
  REGULARIZED=1
  YEAR=1
  YEAR_MODEL=$2
  DATA="$HOME/tessera-test/data/biomassters_year_seasons_01/teacher"
  RUNS="$HOME/tessera-test/data/runs/biomassters_year_teachers_hpc_01/$2"
  if [[ "$1" == "--year-batch8" ]]; then
    YEAR_BATCH8=1
    DATA="${BIO_YEAR_DATA:-$DATA}"
    RUNS="${BIO_YEAR_BATCH8_ROOT:-$HOME/tessera-test/data/runs/biomassters_year_teachers_hpc_batch8_01}/$2"
  fi
elif [[ $# -eq 2 && "$1" == "--resume-ssl" && -f "$2" ]]; then
  SSL_SOURCE=$2
  RUNS="$HOME/tessera-test/data/runs/biomassters_singlemonth_continue_01"
elif [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--batch4 MODEL MODE SUBSET NEW_RUN_ROOT | --regularized | --median90 | --random10 | --three-month full|random10|median90 | --spring-cnn convnext_xl|resnet50 full|random10 | --terramind-fold|--other-fold one_month|three_month random10_02..random10_10 | --year | --year-cnn resnet50|convnext_xl | --year-model|--year-batch8 ssl4eo|dofa | --resume-ssl /path/to/checkpoint__best.pth]" >&2
  exit 2
fi
if [[ ! -f "$DATA/ready.json" ]]; then
  echo "BioMassters is not prepared; see BIOMASSTERS_TEACHERS.md. No training started." >&2
  exit 1
fi
if [[ -e "$RUNS" || ( -n "$BATCH4_MODEL" && -L "$RUNS" ) ]]; then
  echo "Refusing to overwrite existing teacher runs: $RUNS" >&2
  exit 1
fi
case "$YEAR_MODEL" in
  ssl4eo) weights=(pretrained_models/B13_vitl16_mae_ep99.pth) ;;
  dofa) weights=(pretrained_models/DOFA_ViT_large_e100.pth) ;;
  *) weights=(pretrained_models/TerraMind_v1_large.pt)
     if [[ "$YEAR" != 1 && "$TERRAMIND_ONLY" != 1 ]]; then weights+=(pretrained_models/B13_vitl16_mae_ep99.pth pretrained_models/DOFA_ViT_large_e100.pth); fi ;;
esac
if [[ "$OTHER_FOLDS" == 1 ]]; then weights=(pretrained_models/B13_vitl16_mae_ep99.pth pretrained_models/DOFA_ViT_large_e100.pth); fi
case "$CNN_MODEL" in
  convnext_xl) weights=("$HOME/tessera-test/data/pretrained_cnn_01/convnext_xlarge.safetensors") ;;
  resnet50) weights=("$HOME/tessera-test/data/pretrained_cnn_01/resnet50_a1.safetensors") ;;
esac
for file in "${weights[@]}"; do
  [[ "$file" == /* ]] || file="$PANGAEA/$file"
  [[ -f "$file" ]] || { echo "Missing pretrained weights: $file" >&2; exit 1; }
done
for split in train val test; do
  [[ -s "$DATA/${split}_Data_list.csv" ]] || { echo "Missing $split split" >&2; exit 1; }
done
readarray -t stats < <("$PANGAEA/.venv/bin/python" - "$DATA/ready.json" <<'PY'
import json, math, sys
s = json.load(open(sys.argv[1]))["statistics"]
for key in ("mean", "std"):
    values = s[key]
    if len(values) != 11 or not all(math.isfinite(v) and (key != "std" or v > 0) for v in values):
        raise ValueError(f"Invalid optical {key} statistics")
    print("[" + ",".join(map(str, values)) + "]")
PY
)
[[ ${#stats[@]} == 2 ]] || { echo "Invalid statistics" >&2; exit 1; }
cd "$PANGAEA"
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; else export PATH="$PANGAEA/.venv/bin:$PATH"; fi
source env.sh
export PYTHONPATH="$PANGAEA:$HOME/tessera-test${PYTHONPATH:+:$PYTHONPATH}"
export PANGAEA_DIST_BACKEND=gloo
smoke_extra=()
models=(ssl4eo dofa terramind)
if [[ "$THREE_MONTH" == 1 ]]; then smoke_extra+=(--three-month); fi
if [[ "$YEAR" == 1 ]]; then smoke_extra+=(--year); fi
if [[ "$YEAR_BATCH8" == 1 ]]; then smoke_extra+=(--batch-size 8); fi
if [[ -n "$BATCH4_MODEL" ]]; then smoke_extra+=(--batch-size 4 --learning-rate 1e-5); fi
if [[ "$YEAR" == 1 || "$TERRAMIND_ONLY" == 1 ]]; then models=(terramind); fi
if [[ -n "$YEAR_MODEL" ]]; then models=("$YEAR_MODEL"); fi
if [[ "$OTHER_FOLDS" == 1 ]]; then models=(ssl4eo dofa); fi
if [[ -n "$CNN_MODEL" ]]; then models=("$CNN_MODEL"); fi
for model in "${models[@]}"; do
  echo "=== Real-data GPU smoke test: $model ==="
  python -u "$HOME/tessera-test/smoke_biomassters_teachers.py" "$model" --real --data "$DATA" "${smoke_extra[@]}"
done
mkdir "$RUNS"
if [[ -n "$SSL_SOURCE" ]]; then
  python -u "$HOME/tessera-test/adjust_pangaea_resume.py" "$SSL_SOURCE" "$RUNS/resume_ssl4eo.pt" \
    --ready "$DATA/ready.json" --batch-size 4
fi

run_teacher() {
  local name=$1 encoder=$2 batch=$3 lr=$4 eval_interval=$5 bands=$6
  local output="$RUNS/$name"
  local -a extra=()
  if [[ -n "$CNN_MODEL" ]]; then extra+=("hydra.searchpath=[file://$HOME/tessera-test/configs]"); fi
  if [[ "$THREE_MONTH" == 1 ]]; then
    extra+=(dataset._target_=biomassters_three_month.ThreeMonthBioMassters)
  elif [[ "$YEAR" == 1 ]]; then
    extra+=(dataset._target_=biomassters_year_seasons.AnnualBioMassters)
  fi
  if [[ "$name" == terramind ]]; then
    extra+=('~encoder.input_bands.sar')
  elif [[ "$name" == ssl4eo && -n "$SSL_SOURCE" ]]; then
    extra=("ckpt_dir=$RUNS/resume_ssl4eo.pt")
  fi
  if [[ "$REGULARIZED" == 1 ]]; then
    eval_interval=1
    extra+=(preprocessing.train._target_=biomassters_regularization.AugmentedPreprocessor
            task.trainer._target_=biomassters_regularization.EarlyStoppingRegTrainer
            +task.trainer.patience=10)
  fi
  mkdir "$output"
  echo "=== Fine-tuning $name: batch=$batch learning_rate=$lr ==="
  torchrun --standalone --nproc_per_node=1 pangaea/run.py \
    dataset=biomassters "dataset.root_path=$DATA" dataset.multi_temporal=1 dataset.temp=6 \
    "dataset.data_mean.optical=${stats[0]}" "dataset.data_std.optical=${stats[1]}" \
    "encoder=$encoder" "encoder.input_bands=$bands" "${extra[@]}" decoder=reg_upernet preprocessing=cls_resize \
    criterion=mse task=regression finetune=true seed=234 \
    "batch_size=$batch" test_batch_size=1 num_workers=4 test_num_workers=4 \
    "optimizer.lr=$lr" optimizer.weight_decay=0.05 task.trainer.n_epochs=50 \
    "task.trainer.eval_interval=$eval_interval" task.trainer.ckpt_interval=50 \
    task.trainer.precision=fp32 task.trainer.best_metric_key=MSE task.evaluator.inference_mode=whole \
    "work_dir=$output" 2>&1 | tee "$output/launcher.log"
}

batch=4
if [[ "$YEAR_BATCH8" == 1 ]]; then batch=8; fi
if [[ ( "$YEAR" != 1 && "$TERRAMIND_ONLY" != 1 && -z "$CNN_MODEL" ) || "$YEAR_MODEL" == "ssl4eo" ]]; then
  run_teacher ssl4eo ssl4eo_mae_optical_vitl "$batch" 1e-5 1 '{optical:[B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B10,B11,B12]}'
fi
if [[ ( "$YEAR" != 1 && "$TERRAMIND_ONLY" != 1 && -z "$CNN_MODEL" ) || "$YEAR_MODEL" == "dofa" ]]; then
  run_teacher dofa dofa_large "$batch" 1e-5 1 '{optical:[B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12]}'
fi
if [[ -z "$YEAR_MODEL" && "$OTHER_FOLDS" != 1 && -z "$CNN_MODEL" ]]; then
  if [[ -n "$BATCH4_MODEL" ]]; then tm_batch=4; tm_lr=1e-5; else tm_batch=8; tm_lr=1e-4; fi
  run_teacher terramind terramind_large "$tm_batch" "$tm_lr" 5 '{optical:[B1,B2,B3,B4,B5,B6,B7,B8,B8A,B10,B11,B12]}'
fi
case "$CNN_MODEL" in
  convnext_xl) run_teacher convnext_xl convnext_xlarge_in22k_ft_in1k "$batch" 1e-5 1 '{optical:[B4,B3,B2]}' ;;
  resnet50) run_teacher resnet50 resnet50_a1_in1k "$batch" 1e-5 1 '{optical:[B4,B3,B2]}' ;;
esac
