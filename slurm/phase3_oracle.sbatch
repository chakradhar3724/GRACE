#!/bin/bash
# Phase 3 oracle study, one job per dataset (all 1,000 oracle images in one process; results are
# small tables, the per-window logits stay in RAM).
#   sbatch slurm/phase3_oracle.sbatch coco_stuff
#   sbatch slurm/phase3_oracle.sbatch ade20k
# Debug: sbatch --partition=debug --qos=debug --time=00:45:00 slurm/phase3_oracle.sbatch coco_stuff --limit 20 --out $PROJ/results/phase3_debug/coco_stuff
#SBATCH --job-name=grace-p3
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|V100"   # accuracy only (no timing in this job)
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
DS=${1:?dataset: coco_stuff or ade20k}; shift
case $DS in
  coco_stuff) TAR=coco_stuff164k_train_subset ;;
  ade20k)     TAR=ade20k_train_subset ;;
  *) echo "unknown dataset $DS"; exit 1 ;;
esac
LOCAL=${SLURMTMPDIR:?}
tar -xf "$PACKED/$TAR.tar" -C "$LOCAL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python gain_logging/run.py --dataset "$DS" --data "$LOCAL" "$@"
