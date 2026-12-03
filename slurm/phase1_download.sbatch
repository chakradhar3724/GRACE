#!/bin/bash
# Downloads as a CPU batch job. Only works if compute nodes have outbound internet;
# test first in a debug job: curl -sI https://www.google.com | head -1
# Otherwise run `bash data_prep/download.sh` inside tmux on a login node.
#SBATCH --job-name=grace-download
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/grace"
bash data_prep/download.sh "$@"
