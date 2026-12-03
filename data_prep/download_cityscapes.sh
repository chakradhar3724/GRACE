#!/bin/bash
# Cityscapes, lean: download with YOUR cityscapes-dataset.com login, keep only the val split,
# convert to train ids, pack cityscapes_val.tar, delete the 11 GB archive.
# Run INTERACTIVELY inside tmux on a login node (csDownload asks for the login itself;
# never put credentials in a script, and answer "n" if it offers to store them):
#   tmux new -A -s cs 'bash ~/grace/data_prep/download_cityscapes.sh; exec bash'
# After typing the login you can detach with Ctrl-b then d; it keeps running.
set -euo pipefail
source "$(dirname "$0")/paths.sh"
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"

T="$PROJ/data/_cityscapes_tmp"; mkdir -p "$T"
cd "$T"
csDownload -d "$T" gtFine_trainvaltest.zip leftImg8bit_trainvaltest.zip
unzip -tq gtFine_trainvaltest.zip >/dev/null
unzip -tq leftImg8bit_trainvaltest.zip >/dev/null
echo "downloaded; extracting val only"

D="$T/data/cityscapes"; mkdir -p "$D"
unzip -q -o gtFine_trainvaltest.zip 'gtFine/val/*' -d "$D"
unzip -q -o leftImg8bit_trainvaltest.zip 'leftImg8bit/val/*' -d "$D"
rm -f gtFine_trainvaltest.zip leftImg8bit_trainvaltest.zip

# the converter also lists train/ and test/ at the end and crashes if they are missing
mkdir -p "$D/gtFine/train" "$D/gtFine/test"
python "$TOOLS/mmsegmentation/tools/dataset_converters/cityscapes.py" "$D" --nproc 4
DATA="$T/data" python "$CODE/data_prep/sanity_check.py" --data "$T/data" --only cityscapes --full \
  --viz "$PROJ/results/phase1_viz" | tee "$PROJ/results/phase1_sanity_cityscapes.txt"

cd "$T/data"
{ echo cityscapes/leftImg8bit/val; find cityscapes/gtFine/val -name '*_labelTrainIds.png'; } > "$T/list"
tar -cf "$PACKED/cityscapes_val.tar" -T "$T/list"
ls -lh "$PACKED/cityscapes_val.tar"
rm -rf "$T"
echo "Cityscapes val packed. Done."
