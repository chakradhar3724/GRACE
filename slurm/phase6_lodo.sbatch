#!/bin/bash
# Phase 6: leave-one-domain-out estimator test on the 8 val gain logs ($PROJ/results/phase6/val_*), CPU only.
#   sbatch --array=0-4 slurm/phase6_lodo.sbatch [mlp|gbt]
# Task i holds out domain i of: voc context coco ade city. Writes $PROJ/results/phase6/lodo_<model>_<domain>.{json,log}
#SBATCH --job-name=grace-p6lodo
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
MODEL=${1:-mlp}
DOMS=(voc context coco ade city)
DOM=${DOMS[${SLURM_ARRAY_TASK_ID:-0}]}
python -u estimator/lodo.py "$PROJ/results/phase6" --model "$MODEL" --domains "$DOM" \
  --out "$PROJ/results/phase6/lodo_${MODEL}_${DOM}.json"
