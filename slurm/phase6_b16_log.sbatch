#!/bin/bash
# Phase 6 cascade: gain logs of DINO B/8 over B/16 (gain_logging/run.py --base-arch dino_vitb16).
# Same windows, features and stats as phase6_val_log.sbatch; only dcorrect changes (B/16-refined start).
#   sbatch --array=0-1 slurm/phase6_b16_log.sbatch context60 2                 # benchmark val set
#   sbatch --array=0-3 slurm/phase6_b16_log.sbatch ade20k 4 ade20k_train_extra splits/ade20k_extra.txt
#   sbatch --array=0-7 slurm/phase6_b16_log.sbatch coco_stuff 8 coco_stuff164k_train_subset splits/estimator_train.txt
# Writes $PROJ/results/phase6/b16_<val|train>_<dataset>_<i>/{windows.csv, emb.npy, summary.json}.
#SBATCH --job-name=grace-p6b16
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|V100"   # accuracy only (no timing in this job)
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
DS=${1:?dataset}; N=${2:-1}; TAR=${3:-}; SPLIT=${4:-}
shift $(( $# < 4 ? $# : 4 ))
if [ -z "$TAR" ]; then
  case $DS in
    voc21|voc20)            TAR=voc ;;
    context60|context59)    TAR=context ;;
    coco_stuff|coco_object) TAR=coco_stuff164k_val ;;
    ade20k)                 TAR=ade20k ;;
    cityscapes)             TAR=cityscapes_val ;;
    *) echo "unknown dataset $DS"; exit 1 ;;
  esac
  MODE=(--val); KIND=val
else
  MODE=(--split "$SPLIT"); KIND=train
fi
I=${SLURM_ARRAY_TASK_ID:-0}
LOCAL=${SLURMTMPDIR:?}
tar -xf "$PACKED/$TAR.tar" -C "$LOCAL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python gain_logging/run.py --dataset "$DS" "${MODE[@]}" --data "$LOCAL" --features --stream --shard "$I/$N" \
  --base-arch dino_vitb16 --out "$PROJ/results/phase6/${OUT_PREFIX:-b16}_${KIND}_${DS}_$I" "$@"
