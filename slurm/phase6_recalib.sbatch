#!/bin/bash
# Phase 6c: non-transductive calibration (source val windows only) of the LODO estimators. CPU only.
#   sbatch --array=0-9 slurm/phase6_recalib.sbatch
# Task i: domain i%5 of voc context coco ade city; i<5 -> lodo (gate B/8), i>=5 -> lodo16 (cascade, --tag b16).
# Writes $PROJ/results/phase6/estimators/{grace_lodo[16]src_<dataset>.pt, lodo[16]src_<domain>.json}
#SBATCH --job-name=grace-p6cal
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
DOMS=(voc context coco ade city)
i=${SLURM_ARRAY_TASK_ID:-0}
TAG=(); [ "$i" -ge 5 ] && TAG=(--tag b16)
python -u estimator/recalibrate_source.py --domain "${DOMS[$((i % 5))]}" --val "$PROJ/results/phase6" \
  --est "$PROJ/results/phase6/estimators" "${TAG[@]}"
