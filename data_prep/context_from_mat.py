#!/usr/bin/env python
"""Pascal Context (60 = 59 + background) labels from the ORIGINAL Stanford release.

Fallback for MMSeg's tools/dataset_converters/pascal_context.py, whose input
(trainval_merged.json on codalabuser.blob.core.windows.net) is offline as of 2026-12.
Input:  https://cs.stanford.edu/~roozbeh/pascal-context/trainval.tar.gz  (one .mat per image,
        LabelMap with the 459 full-scene class ids, plus labels.txt "id: name").
Output, identical layout to the MMSeg converter:
  VOC2010/SegmentationClassContext/<id>.png   (uint8, 0 = background, 1..59 classes)
  VOC2010/ImageSets/SegmentationContext/{train,val}.txt
Mapping: MMSeg's own _mapping table (459-space ids of the 59 classes, + 0), sorted, -> 0..59.
Ids outside the 59 become 0 (background), which is what the JSON route produces too
(Detail.getMask paints only annotated categories; the MMSeg script asserts all are in _mapping).
Split: VOC2010 ImageSets/Main/{train,val}.txt (4,998 / 5,105 images) restricted to images with a .mat.

    python data_prep/context_from_mat.py --devkit $DATA/VOCdevkit --mat-dir $RAW/context/trainval \
        --labels $RAW/context/labels.txt --classes $TOOLS/ProxyCLIP/configs/cls_context60.txt
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

MAPPING = np.sort(np.array([
    0, 2, 259, 260, 415, 324, 9, 258, 144, 18, 19, 22, 23, 397, 25, 284,
    158, 159, 416, 33, 162, 420, 454, 295, 296, 427, 44, 45, 46, 308, 59,
    440, 445, 31, 232, 65, 354, 424, 68, 326, 72, 458, 34, 207, 80, 355,
    85, 347, 220, 349, 360, 98, 187, 104, 105, 366, 189, 368, 113, 115]))
LUT = np.zeros(1024, dtype=np.uint8)
LUT[MAPPING] = np.arange(len(MAPPING), dtype=np.uint8)


def convert(args):
    mat, out = args
    lm = loadmat(mat)["LabelMap"].astype(np.int64)
    Image.fromarray(LUT[lm]).save(out)
    return lm.shape


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--devkit", type=Path, required=True)
    ap.add_argument("--mat-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--classes", type=Path, help="ProxyCLIP cls_context60.txt, to print a name check")
    ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()

    names = {}
    for line in a.labels.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            names[int(k)] = v.strip()
    ours = ["background"] + [names[int(i)] for i in MAPPING[1:]]
    if a.classes:
        theirs = [l.split(";")[0].split(",")[0].strip() for l in a.classes.read_text().splitlines() if l.strip()]
        print("idx  stanford-name            proxyclip-name")
        bad = 0
        for i, (x, y) in enumerate(zip(ours, theirs)):
            same = x.replace(" ", "").lower() == y.replace(" ", "").lower()
            bad += not same
            print(f"{i:3d}  {x:24s} {y:24s} {'' if same else '<-- differs'}")
        print(f"{len(ours)} vs {len(theirs)} classes, {bad} name differences (synonyms are fine, order must match)")

    voc = a.devkit / "VOC2010"
    out_dir = voc / "SegmentationClassContext"
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = voc / "ImageSets" / "SegmentationContext"
    sets.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split in ("train", "val"):
        ids = [i.strip() for i in (voc / "ImageSets" / "Main" / f"{split}.txt").read_text().split()]
        ids = [i for i in ids if (a.mat_dir / f"{i}.mat").exists()]
        (sets / f"{split}.txt").write_text("\n".join(sorted(ids)) + "\n")
        print(f"{split}: {len(ids)} images")
        jobs += [(a.mat_dir / f"{i}.mat", out_dir / f"{i}.png") for i in ids]
    with Pool(a.nproc) as p:
        for n, _ in enumerate(p.imap_unordered(convert, jobs, chunksize=64), 1):
            if n % 2000 == 0:
                print(f"  {n}/{len(jobs)}")
    print("done", len(jobs))


if __name__ == "__main__":
    main()
