# Source in every job and interactive session:  source envs/env_vars.sh
# Keeps all model caches in project storage (home is only 25 GB) and lets jobs run on
# compute nodes without internet once weights are pre-downloaded (baselines/setup_baselines.sh).
source "$(dirname "${BASH_SOURCE[0]}")/../data_prep/paths.sh"

export CACHE="$PROJ/cache"
export TORCH_HOME="$CACHE/torch"          # torch.hub: DINO / DINOv2 repos + weights
export HF_HOME="$CACHE/huggingface"       # open_clip weights hosted on the HF hub
export PYTHONPATH="$CODE:${PYTHONPATH:-}"
mkdir -p "$TORCH_HOME" "$HF_HOME"
# Note: the OpenAI `clip` package (NACLIP, SCLIP) always caches in ~/.cache/clip; that is fine.

# After setup_baselines.sh has cached everything, force offline mode on compute nodes:
export HF_HUB_OFFLINE=1
