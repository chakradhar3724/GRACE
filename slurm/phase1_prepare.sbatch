#!/bin/bash
# Convert -> sanity check -> file lists -> pack, as one CPU job.
#   sbatch slurm/phase1_prepare.sbatch
# Each step can also be run alone; see data_prep/README.md.
#SBATCH --job-name=grace-prepare
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/grace"
source data_prep/paths.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"

bash data_prep/convert.sh
python data_prep/sanity_check.py --data "$DATA" --viz "$PROJ/results/phase1_viz" --full
python data_prep/make_file_lists.py --data "$DATA" --out splits
bash data_prep/pack.sh
echo "Phase 1 prepare finished. Commit splits/ and check $PROJ/results/phase1_viz."
