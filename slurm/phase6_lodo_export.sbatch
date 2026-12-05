#!/bin/bash
# Phase 6: label-free (leave-one-domain-out) estimator ensembles, exported per target dataset. CPU only.
#   sbatch --array=0-4 slurm/phase6_lodo_export.sbatch
# Task i holds out domain i of: voc context coco ade city.
# Writes $PROJ/results/phase6/estimators/{grace_lodo_<dataset>.pt, scores_lodo_<dataset>.csv, lodo_<domain>.json}
#SBATCH --job-name=grace-p6exp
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
DOMS=(voc context coco ade city)
python -u estimator/lodo_export.py --domain "${DOMS[${SLURM_ARRAY_TASK_ID:-0}]}" --val "$PROJ/results/phase6" \
  --train "$PROJ/results/phase4" --out "$PROJ/results/phase6/estimators" "$@"
