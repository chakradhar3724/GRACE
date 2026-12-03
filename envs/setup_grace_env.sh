#!/bin/bash
# Phase 0 (c03): Miniforge + ONE env "grace" for both dataset prep and all models.
# One env instead of two saves ~3 GB of the group quota.
# ProxyCLIP's requirements.txt is not installable as is (numpy 2.0 with torch 1.13, horovod,
# a bogus "skimage" line, and a pip package "myutils" that shadows its own myutils.py), so the
# working subset is pinned here: torch 1.13.1+cu117 (A100/V100 OK, not H100), mmcv 2.0.1,
# mmengine 0.8.4, mmseg 1.1.1, timm 0.4.12, numpy<2.
# Run on a login node:  bash envs/setup_grace_env.sh
set -euo pipefail
source "$(dirname "$0")/../data_prep/paths.sh"
export PIP_NO_CACHE_DIR=1

MF="$PROJ/envs/miniforge"
if [ ! -x "$MF/bin/conda" ]; then
  mkdir -p "$PROJ/envs"
  f="$(mktemp -d)/mf.sh"
  wget -q -O "$f" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$f" -b -p "$MF"
  rm -f "$f"
fi
source "$MF/bin/activate"
export CONDA_PKGS_DIRS="$PROJ/envs/pkgs"   # keep conda's package cache out of home

ENV="$PROJ/envs/grace"
[ -d "$ENV" ] || mamba create -y -p "$ENV" python=3.10 pip unzip   # compute nodes have no unzip
conda activate "$ENV"

pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install "numpy<2" mmengine==0.8.4
pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html
pip install mmsegmentation==1.1.1 timm==0.4.12 einops==0.3.0 ftfy==6.2.0 regex openpyxl==3.1.2 \
  opencv-python-headless==4.8.0.76 pycocotools scipy==1.11.4 matplotlib tqdm \
  transformers==4.37.2 huggingface_hub==0.23.0 safetensors==0.4.3 \
  fvcore pytest "setuptools<70" ftfy nltk yapf==0.40.1   # mmengine 0.8.4 breaks with yapf>=0.40.2
# dataset prep tools (were grace-prep)
pip install cityscapesscripts
pip install cython scikit-image
pip install --no-build-isolation "git+https://github.com/zhanghang1989/detail-api.git#subdirectory=PythonAPI"

conda clean -y --all
python - <<'EOF'
import torch, torchvision, mmcv, mmengine, mmseg, timm, numpy, fvcore, detail, cityscapesscripts
from mmcv.ops import nms  # compiled ops present
print("torch", torch.__version__, "cuda", torch.version.cuda, "| mmcv", mmcv.__version__,
      "| mmseg", mmseg.__version__, "| timm", timm.__version__, "| numpy", numpy.__version__)
print("grace env OK")
EOF
conda env export -p "$ENV" --no-builds > "$CODE/envs/grace.yml"
du -sh "$MF" "$ENV"
