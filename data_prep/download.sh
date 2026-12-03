#!/bin/bash
# Download and extract COCO-Stuff, Pascal VOC 2012, Pascal VOC 2010 + Context JSON, and ADE20K.
# Cityscapes needs your login, so it has its own script (download_cityscapes.sh).
#
# Safe to rerun: wget -c resumes, finished extractions are skipped.
#   bash data_prep/download.sh            # everything
#   bash data_prep/download.sh ade voc    # only some datasets: coco voc context ade
# Run in tmux on a login/transfer node, or via slurm/phase1_download.sbatch if
# compute nodes have outbound internet (check first: curl -sI https://www.google.com).
set -euo pipefail
source "$(dirname "$0")/paths.sh"

WANT=("$@"); [ ${#WANT[@]} -eq 0 ] && WANT=(coco voc context ade)
want() { [[ " ${WANT[*]} " == *" $1 "* ]]; }

fetch() {  # fetch URL -> $RAW/<name>, then test the archive
  local url="$1" out="$RAW/$(basename "$1")"
  echo ">> $url"
  wget -c -q --show-progress -O "$out" "$url"
  case "$out" in
    *.zip) unzip -tq "$out" >/dev/null ;;
    *.tar) tar -tf "$out" >/dev/null ;;
    *.tar.gz) tar -tzf "$out" >/dev/null ;;
  esac
  echo "   OK $(du -h "$out" | cut -f1)  $out"
}
extract_once() {  # extract_once <archive> <dest> <marker-path-that-exists-when-done>
  local arc="$1" dest="$2" marker="$3"
  if [ -e "$marker" ]; then echo "   skip extract ($marker exists)"; return; fi
  mkdir -p "$dest"
  case "$arc" in
    *.zip) unzip -q -o "$arc" -d "$dest" ;;
    *.tar) tar -xf "$arc" -C "$dest" ;;
  esac
  [ "${DROP_RAW:-0}" = 1 ] && rm -f "$arc"   # lean mode: free node-local disk as we go
  return 0
}

if want coco; then
  D="$DATA/coco_stuff164k"
  fetch http://images.cocodataset.org/zips/train2017.zip
  fetch http://images.cocodataset.org/zips/val2017.zip
  fetch http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
  extract_once "$RAW/train2017.zip" "$D/images" "$D/images/train2017"
  extract_once "$RAW/val2017.zip"   "$D/images" "$D/images/val2017"
  extract_once "$RAW/stuffthingmaps_trainval2017.zip" "$D/annotations" "$D/annotations/val2017"
fi

if want voc; then
  fetch http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
  extract_once "$RAW/VOCtrainval_11-May-2012.tar" "$DATA" "$DATA/VOCdevkit/VOC2012"
fi

if want context; then
  fetch http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar
  extract_once "$RAW/VOCtrainval_03-May-2010.tar" "$DATA" "$DATA/VOCdevkit/VOC2010"
  J="$DATA/VOCdevkit/VOC2010/trainval_merged.json"
  if [ ! -s "$J" ]; then
    # Link used by MMSegmentation's docs. This host has been unreliable; if it fails,
    # get trainval_merged.json from a mirror and place it at the path above.
    wget -c -q --show-progress -O "$J" https://codalabuser.blob.core.windows.net/public/trainval_merged.json \
      || { rm -f "$J"; echo "WARN: trainval_merged.json unavailable; using the Stanford .mat release instead"; }
  fi
  if [ ! -s "$J" ]; then   # fallback, see data_prep/context_from_mat.py
    fetch https://cs.stanford.edu/~roozbeh/pascal-context/trainval.tar.gz
    mkdir -p "$RAW/context"
    [ -d "$RAW/context/trainval" ] || tar -xzf "$RAW/trainval.tar.gz" -C "$RAW/context"   # + labels.txt
  fi
fi

if want ade; then
  fetch http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
  extract_once "$RAW/ADEChallengeData2016.zip" "$DATA/ade" "$DATA/ade/ADEChallengeData2016"
fi

echo "Done: ${WANT[*]}. Next: bash data_prep/download_cityscapes.sh, then data_prep/convert.sh"
