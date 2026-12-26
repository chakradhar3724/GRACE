#!/bin/bash
# Class-balanced label-free estimators (gate): train leave-one-domain-out, then calibrate on source windows only. CPU.
#   sbatch --array=0-4 slurm/phase7_export.sbatch  -> $PROJ/results/phase7/estimators/grace_lodocb[src]_<dataset>.pt
#SBATCH --job-name=grace-p7exp
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
DOMS=(voc context coco ade city); D=${DOMS[${SLURM_ARRAY_TASK_ID:-0}]}; E="$PROJ/results/phase7/estimators"
python -u estimator/lodo_export.py --domain "$D" --val "$PROJ/results/phase6" --train "$PROJ/results/phase4" \
  --class-logs "$PROJ/results/phase7" --out "$E"
python -u estimator/recalibrate_source.py --domain "$D" --val "$PROJ/results/phase6" --est "$E" --name lodocb
