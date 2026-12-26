#!/bin/bash
# Class-balanced target: per-class gain logs (class_deltas.npz) matching existing gain logs. Features are NOT recomputed;
# rows are joined to results/phase6/val_* and results/phase4/* by (name, win).
#   sbatch --array=0-N slurm/phase7_class_log.sbatch   one line of slurm/jobs/phase7_class_log.txt per task:
#   <tar without .tar> <output name> <run.py args>
#SBATCH --job-name=grace-p7log
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|V100"
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
export PACKED="${PACKED:-$PROJ/data/_packed}"
LINE=$(grep -v '^#' slurm/jobs/phase7_class_log.txt | sed -n "$((${SLURM_ARRAY_TASK_ID:-0} + 1))p")
read -r TAR NAME ARGS <<< "$LINE"
LOCAL=${SLURMTMPDIR:?}
tar -xf "$PACKED/$TAR.tar" -C "$LOCAL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
python gain_logging/run.py $ARGS --data "$LOCAL" --stream --class-deltas \
  --out "$PROJ/results/${OUT_ROOT:-phase7}/$NAME" "$@"
