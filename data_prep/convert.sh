#!/bin/bash
# Convert raw annotations into the label formats the baseline configs read.
# COCO-Object reads the raw COCO-Stuff maps, so the steps are independent of each other.
#   bash data_prep/convert.sh                     # all
#   bash data_prep/convert.sh coco_stuff coco_object context cityscapes
# CPU only; run via slurm/phase1_prepare.sbatch (COCO-Stuff train takes a while).
set -euo pipefail
source "$(dirname "$0")/paths.sh"
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"

NPROC="${SLURM_CPUS_PER_TASK:-8}"
MMSEG="$TOOLS/mmsegmentation/tools/dataset_converters"
WANT=("$@"); [ ${#WANT[@]} -eq 0 ] && WANT=(coco_stuff coco_object context cityscapes)
want() { [[ " ${WANT[*]} " == *" $1 "* ]]; }

if want coco_stuff; then
  # 182 raw COCO ids -> 171 train ids: writes annotations/{train,val}2017/*_labelTrainIds.png
  python "$MMSEG/coco_stuff164k.py" "$DATA/coco_stuff164k" --nproc "$NPROC"
fi

if want coco_object; then
  # 80 things + background, built from the RAW stuffthingmaps (ids > 90 -> background 0, things -> 1..80):
  # writes annotations/{train,val}2017/*_instanceTrainIds.png. Checked against ProxyCLIP @ 361e173.
  # The script imports mmcv 1.x helpers; the shim maps them to mmengine for this call only.
  # It asserts all 123,287 train+val maps are present, so download COCO-Stuff fully first.
  PYTHONPATH="$CODE/data_prep/shims:${PYTHONPATH:-}" \
    python "$TOOLS/ProxyCLIP/datasets/cvt_coco_object.py" "$DATA/coco_stuff164k" --nproc "$NPROC"
fi

if want context; then
  # Writes VOC2010/SegmentationClassContext and ImageSets/SegmentationContext/{train,val}.txt.
  # One conversion serves both Context-60 and Context-59 (59 drops background in the config).
  if [ -s "$DATA/VOCdevkit/VOC2010/trainval_merged.json" ]; then
    python "$MMSEG/pascal_context.py" "$DATA/VOCdevkit" "$DATA/VOCdevkit/VOC2010/trainval_merged.json"
  else   # the JSON host is offline: same labels from the original Stanford .mat files
    python "$CODE/data_prep/context_from_mat.py" --devkit "$DATA/VOCdevkit" --mat-dir "$RAW/context/trainval" \
      --labels "$RAW/context/labels.txt" --classes "$TOOLS/ProxyCLIP/configs/cls_context60.txt" --nproc "$NPROC"
  fi
fi

if want cityscapes; then
  # Label ids -> 19 train ids: writes gtFine/*/*_gtFine_labelTrainIds.png
  python "$MMSEG/cityscapes.py" "$DATA/cityscapes" --nproc "$NPROC"
fi

echo "Converted: ${WANT[*]}. Next: python data_prep/sanity_check.py --data $DATA"
