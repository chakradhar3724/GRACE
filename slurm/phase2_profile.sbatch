#!/bin/bash
# Phase 2 cost profile for every dataset preset and both proxy VFMs (one GPU, sequential so
# all numbers come from the same card).   sbatch slurm/phase2_profile.sbatch
#SBATCH --job-name=grace-p2-cost
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --constraint=A100
# (no --exclusive: it queued for 3 days on CCR; one dedicated A100 is requested instead)
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
nvidia-smi
for vfm in dino dinov2; do
  for ds in voc21 context60 coco_stuff ade20k cityscapes; do
    python eval/profile_cost.py --dataset $ds --vfm $vfm
  done
done
