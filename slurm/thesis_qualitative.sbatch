#!/bin/bash
# Thesis qualitative dump: phase2_reproduce.sbatch with GRACE_DUMP=<out>/dump (see slurm/jobs/thesis_qualitative.txt)
#   N=$(grep -cv '^\s*#\|^\s*$' slurm/jobs/phase2_reproduce.txt)
#   sbatch --array=0-$((N-1))%4 slurm/phase2_reproduce.sbatch
# Test first:  sbatch --partition=debug --qos=debug --time=00:30:00 --array=0 \
#                     slurm/phase2_reproduce.sbatch --limit 20
#SBATCH --job-name=grace-qual
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|V100"   # accuracy only; timing jobs stay A100
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"

JOBS=slurm/jobs/${JOBS_FILE:-phase2_reproduce.txt}
mapfile -t LINES < <(grep -v '^\s*#' "$JOBS" | grep -v '^\s*$')
ARGS=${LINES[$SLURM_ARRAY_TASK_ID]}
echo "task $SLURM_ARRAY_TASK_ID: $ARGS $*"

# copy the needed dataset to node-local scratch (fast reads), see data_prep/pack.sh
DS=$(sed -E 's/.*--dataset ([a-z0-9_]+).*/\1/' <<<"$ARGS")
case $DS in
  voc21|voc20)            TARS=(voc) ;;
  context60|context59)    TARS=(context) ;;
  coco_stuff|coco_object) TARS=(coco_stuff164k_val) ;;
  ade20k)                 TARS=(ade20k) ;;
  cityscapes)             TARS=(cityscapes_val) ;;
  *) echo "no --dataset in: $ARGS"; exit 1 ;;
esac
LOCAL=${SLURMTMPDIR:-/scratch/$USER/$SLURM_JOB_ID}
mkdir -p "$LOCAL"
for t in "${TARS[@]}"; do tar -xf "$PACKED/$t.tar" -C "$LOCAL"; done

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OUTDIR=$(sed -E "s/.*--out ([^ ]+).*/\1/" <<<"$ARGS")
export GRACE_DUMP="$OUTDIR/dump"
python eval/run_eval.py $ARGS --data "$LOCAL" "$@"
