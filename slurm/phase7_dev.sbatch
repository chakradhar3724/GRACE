#!/bin/bash
# Class-balanced target, development test on held-out train images. CPU only. Tasks 0-4: COCO seeds, 5-9: ADE20K seeds.
#   J=$(sbatch --parsable --array=0-9 slurm/phase7_dev.sbatch)
#   sbatch --dependency=afterok:$J slurm/phase7_dev.sbatch report
#SBATCH --job-name=grace-p7dev
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
if [ "${1:-}" = report ]; then python -u estimator/class_target.py --report; exit; fi
D=(coco ade); i=${SLURM_ARRAY_TASK_ID:?}
python -u estimator/class_target.py --fit "${D[$((i / 5))]}" --seed $((i % 5))
