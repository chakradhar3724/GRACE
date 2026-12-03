#!/bin/bash
# Phase 2 mask checks with real weights on 50 VOC val images, for both proxy VFMs.
#   sbatch slurm/phase2_mask_check.sbatch
#SBATCH --job-name=grace-p2-mask
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|V100"   # accuracy only; timing jobs stay A100
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
LOCAL=${SLURMTMPDIR:?}
tar -xf "$PACKED/voc.tar" -C "$LOCAL"
rc=0
for vfm in dino dinov2; do for wb in 32 1; do
  python eval/mask_check.py --images "$LOCAL/VOCdevkit/VOC2012/JPEGImages" --n 50 --vfm $vfm --window-batch $wb || rc=1
done; done
exit $rc
