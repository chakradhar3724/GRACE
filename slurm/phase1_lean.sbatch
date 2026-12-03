#!/bin/bash
# Phase 1 in one job, on node-local scratch (the group quota cannot hold the raw data).
# download -> extract (archives deleted as we go) -> convert -> sanity check -> file lists -> pack.
# Only the packed val sets + train subsets (~10 GB) and the previews land in project storage.
# Cityscapes is separate (needs your login): slurm/phase1_cityscapes.sh.
#   sbatch slurm/phase1_lean.sbatch
#SBATCH --job-name=grace-p1-lean
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/grace"
export WORK="${SLURMTMPDIR:?no node-local scratch}"
export DATA="$WORK/data" RAW="$WORK/raw" DROP_RAW=1
source data_prep/paths.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
mkdir -p "$PROJ/results"
df -h "$WORK"
free_gb=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
(( free_gb >= 80 )) || { echo "only ${free_gb} GB on node-local scratch; need ~80 GB peak"; exit 1; }
t0=$SECONDS; step() { echo; echo "=== $1  ($(( (SECONDS-t0)/60 )) min)"; df -h "$WORK" | tail -1; }

step download;    bash data_prep/download.sh coco voc context ade
step convert;     bash data_prep/convert.sh coco_stuff coco_object context
step sanity;      python data_prep/sanity_check.py --data "$DATA" --full --viz "$PROJ/results/phase1_viz" \
                    --only voc21 voc20 context60 context59 coco_stuff coco_object ade20k \
                    | tee "$PROJ/results/phase1_sanity.txt"
step file_lists;  python data_prep/make_file_lists.py --data "$DATA" --out splits
step pack;        bash data_prep/pack.sh
step done
du -sh "$PACKED"
