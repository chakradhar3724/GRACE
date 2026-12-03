#!/bin/bash
# Pack what later phases need into uncompressed .tar files in $PACKED (project storage).
# Lean by design (the group quota is small): val splits only, plus the Phase 3/4 train subsets
# named in splits/. Everything else stays on node-local scratch and is wiped with the job.
#   bash data_prep/pack.sh            # needs splits/*.txt from make_file_lists.py
set -euo pipefail
source "$(dirname "$0")/paths.sh"
SPLITS="${SPLITS:-$CODE/splits}"
cd "$DATA"
L=$(mktemp -d)

pack() {  # pack <name> <file-with-paths relative to $DATA>
  local name="$1" list="$2"
  echo ">> $name.tar ($(wc -l < "$list") entries)"
  tar -cf "$PACKED/$name.tar.tmp" -T "$list" && mv "$PACKED/$name.tar.tmp" "$PACKED/$name.tar"
  echo "   $(du -h "$PACKED/$name.tar" | cut -f1)"
}
ids_to() {  # ids_to <idfile> <prefix> <suffix>  -> paths
  sed -e "s#^#$2#" -e "s#\$#$3#" "$1"
}

# ---- evaluation: val only (paths exactly as ProxyCLIP's configs read them)
V=VOCdevkit/VOC2012
{ ids_to $V/ImageSets/Segmentation/val.txt $V/JPEGImages/ .jpg
  ids_to $V/ImageSets/Segmentation/val.txt $V/SegmentationClass/ .png
  echo $V/ImageSets/Segmentation; } > "$L/voc"
pack voc "$L/voc"

C=VOCdevkit/VOC2010
{ ids_to $C/ImageSets/SegmentationContext/val.txt $C/JPEGImages/ .jpg
  ids_to $C/ImageSets/SegmentationContext/val.txt $C/SegmentationClassContext/ .png
  echo $C/ImageSets/SegmentationContext; } > "$L/context"
pack context "$L/context"

# COCO-Stuff and COCO-Object share images; the val annotation dir holds both label files
{ echo coco_stuff164k/images/val2017
  ls coco_stuff164k/annotations/val2017 | grep -E '_(labelTrainIds|instanceTrainIds)\.png$' \
    | sed 's#^#coco_stuff164k/annotations/val2017/#'; } > "$L/coco_val"
pack coco_stuff164k_val "$L/coco_val"

A=ade/ADEChallengeData2016
{ echo $A/images/validation; echo $A/annotations/validation; } > "$L/ade_val"
pack ade20k "$L/ade_val"

if [ -d cityscapes/leftImg8bit/val ]; then
  { echo cityscapes/leftImg8bit/val
    find cityscapes/gtFine/val -name '*_labelTrainIds.png'; } > "$L/city"
  pack cityscapes_val "$L/city"
fi

# ---- Phase 3/4 train subsets (only the images in splits/)
if [ -f "$SPLITS/oracle_coco_stuff.txt" ]; then
  cat "$SPLITS"/oracle_coco_stuff.txt "$SPLITS"/estimator_train.txt "$SPLITS"/estimator_val.txt | sort -u > "$L/coco_ids"
  { ids_to "$L/coco_ids" coco_stuff164k/images/train2017/ .jpg
    ids_to "$L/coco_ids" coco_stuff164k/annotations/train2017/ _labelTrainIds.png; } > "$L/coco_tr"
  pack coco_stuff164k_train_subset "$L/coco_tr"
  { ids_to "$SPLITS/oracle_ade20k.txt" $A/images/training/ .jpg
    ids_to "$SPLITS/oracle_ade20k.txt" $A/annotations/training/ .png; } > "$L/ade_tr"
  pack ade20k_train_subset "$L/ade_tr"
fi
rm -rf "$L"
ls -lh "$PACKED"
