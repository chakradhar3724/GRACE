#!/bin/bash
# Phase 4: equality + GPU timing of estimator/features.py vs features_ref.py on real images.
#   sbatch slurm/phase4_bench.sbatch coco_stuff --limit 100 --out $PROJ/results/phase4/bench
#SBATCH --job-name=grace-p4bench
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gpus-per-node=1
#SBATCH --constraint=V100   # same GPU as the Phase 4 v1 feature timing
#SBATCH --time=00:45:00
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
python estimator/bench_features.py --dataset "$DS" --data "$LOCAL" "$@"
