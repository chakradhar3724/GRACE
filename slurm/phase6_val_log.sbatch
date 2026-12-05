#!/bin/bash
# Phase 6: gain logs + estimator features on a benchmark's own val set (for leave-one-dataset-out estimators).
#   sbatch --array=0-1 slurm/phase6_val_log.sbatch context60 2      # dataset, number of shards
# Writes $PROJ/results/phase6/val_<dataset>_<i>/{windows.csv, emb.npy, summary.json}. Extra args go to run.py
# (e.g. --limit 10 for a test).
#SBATCH --job-name=grace-p6log
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|V100"   # accuracy only (no timing in this job)
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
DS=${1:?dataset}; N=${2:-1}; shift 2 || shift $#
case $DS in
  voc21|voc20)            TAR=voc ;;
  context60|context59)    TAR=context ;;
  coco_stuff|coco_object) TAR=coco_stuff164k_val ;;
  ade20k)                 TAR=ade20k ;;
  cityscapes)             TAR=cityscapes_val ;;
  *) echo "unknown dataset $DS"; exit 1 ;;
esac
I=${SLURM_ARRAY_TASK_ID:-0}
LOCAL=${SLURMTMPDIR:?}
tar -xf "$PACKED/$TAR.tar" -C "$LOCAL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python gain_logging/run.py --dataset "$DS" --val --data "$LOCAL" --features --stream --shard "$I/$N" \
  --out "$PROJ/results/phase6/${OUT_PREFIX:-val}_${DS}_$I" "$@"
