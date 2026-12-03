#!/bin/bash
# Phase 2, task 1: clone the baselines at pinned commits and pre-download every model weight.
# Run on a LOGIN node (needs internet), inside the `grace` env:
#   source envs/env_vars.sh && conda activate $PROJ/envs/grace && bash baselines/setup_baselines.sh
#
# Pinned commits are the repository heads on 2026-12-01. If you deliberately move to a newer
# commit, change it here and note why in baselines/README.md.
set -euo pipefail
cd "$(dirname "$0")"
unset HF_HUB_OFFLINE   # this script is the one place that downloads

clone_pinned() {  # clone_pinned <dir> <url> <commit>
  local dir="$1" url="$2" commit="$3"
  [ -d "$dir/.git" ] || git clone "$url" "$dir"
  git -C "$dir" fetch -q origin
  git -C "$dir" checkout -q "$commit"
  echo "$dir @ $(git -C "$dir" rev-parse --short HEAD)"
}

clone_pinned ProxyCLIP     https://github.com/mc-lan/ProxyCLIP.git         361e1734ab262db564eba59d1b5d9643a2134330
clone_pinned NACLIP        https://github.com/sinahmr/NACLIP.git           7f2bb0ab8389e270bae1c4750ffcfe161a73e42c
clone_pinned SCLIP         https://github.com/wangf3014/SCLIP.git          3608360267b6130c1ef18090d7289f17c771cb90
clone_pinned clip_dinoiser https://github.com/wysoczanska/clip_dinoiser.git a954aae6fb61f5ff18834e50a0c78a2258cd9afb
# Trident is not needed until Phase 6 (task f03). Add it here then, with its own commit.

# ---- Pre-download weights so compute nodes never need internet ----
python - <<'EOF'
import torch
# ProxyCLIP proxies (torch.hub -> $TORCH_HOME)
torch.hub.load('facebookresearch/dino:main', 'dino_vitb8')
# DINOv2 main (since 2025-06-11) calls F.scaled_dot_product_attention, absent in torch 1.13.
# Pin the cached hub code to 4d83ffd (2025-05-19); ProxyCLIP's torch.hub.load('facebookresearch/dinov2')
# then reuses this cache ("Using cache found ... facebookresearch_dinov2_main").
import os, shutil, urllib.request, zipfile, io
hub = torch.hub.get_dir(); dst = os.path.join(hub, 'facebookresearch_dinov2_main')
sha = '4d83ffd4f4b39df112cef7ed7833de7ebf3a202e'
if not os.path.exists(os.path.join(dst, '.pinned_' + sha)):
    shutil.rmtree(dst, ignore_errors=True)
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f'https://github.com/facebookresearch/dinov2/archive/{sha}.zip').read()))
    z.extractall(hub); os.rename(os.path.join(hub, f'dinov2-{sha}'), dst)
    open(os.path.join(dst, '.pinned_' + sha), 'w').close()
torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
print("DINO ViT-B/8 and DINOv2 ViT-B/14-reg cached")
EOF

# ProxyCLIP's vendored open_clip, OpenAI ViT-B/16 weights
(cd ProxyCLIP && python -c "from open_clip import create_model; create_model('ViT-B/16', pretrained='openai'); print('open_clip ViT-B/16 cached')")
# NACLIP / SCLIP use the OpenAI `clip` package, which always caches in ~/.cache/clip (~350 MB, fine for home)
(cd NACLIP && python -c "import clip; clip.load('ViT-B/16', device='cpu', jit=False); print('clip ViT-B/16 cached')")

echo
echo "CLIP-DINOiser: follow clip_dinoiser/README.md for its checkpoint (it uses MMSeg 0.x;"
echo "check its requirements and build a separate env if they conflict with \$PROJ/envs/grace)."
echo "Done. Record the commits above in baselines/README.md."
