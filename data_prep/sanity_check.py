#!/usr/bin/env python
"""Phase 1 sanity check for the eight GRACE benchmarks.

For each benchmark it checks:
  1. the number of val images matches the published count,
  2. every image has an annotation and vice versa,
  3. label values in a sample of masks stay inside the valid range (+ 255 ignore),
  4. (with --viz) saves 5 image / mask pairs side by side for a visual check.

Exits with code 1 if any check fails, so a Slurm job shows FAILED.

    python data_prep/sanity_check.py --data $DATA --viz $PROJ/results/phase1_viz
    python data_prep/sanity_check.py --data $DATA --only ade20k cityscapes --full
"""
import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Bench:
    name: str
    img_dir: str        # relative to --data
    ann_dir: str
    img_suffix: str
    ann_suffix: str
    expected: int       # number of val images
    valid: tuple        # (lo, hi) inclusive range of label values in the mask file, 255 always allowed
    split_file: str = None  # if set, only ids listed here are used (VOC, Context)
    recursive: bool = False # Cityscapes keeps images in city subfolders
    note: str = ""


# Ranges are for the files on disk. Configs then remap them, e.g. ADE20K and Context-59
# use reduce_zero_label (0 -> ignore), VOC-20 ignores background.
BENCHES = [
    Bench("voc21", "VOCdevkit/VOC2012/JPEGImages", "VOCdevkit/VOC2012/SegmentationClass",
          ".jpg", ".png", 1449, (0, 20), "VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt",
          note="21 classes incl. background"),
    Bench("voc20", "VOCdevkit/VOC2012/JPEGImages", "VOCdevkit/VOC2012/SegmentationClass",
          ".jpg", ".png", 1449, (0, 20), "VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt",
          note="same files as voc21; background ignored by the config"),
    Bench("context60", "VOCdevkit/VOC2010/JPEGImages", "VOCdevkit/VOC2010/SegmentationClassContext",
          ".jpg", ".png", 5105, (0, 59), "VOCdevkit/VOC2010/ImageSets/SegmentationContext/val.txt",
          note="0 = background"),
    Bench("context59", "VOCdevkit/VOC2010/JPEGImages", "VOCdevkit/VOC2010/SegmentationClassContext",
          ".jpg", ".png", 5105, (0, 59), "VOCdevkit/VOC2010/ImageSets/SegmentationContext/val.txt",
          note="same files; reduce_zero_label drops background"),
    Bench("coco_stuff", "coco_stuff164k/images/val2017", "coco_stuff164k/annotations/val2017",
          ".jpg", "_labelTrainIds.png", 5000, (0, 170), note="171 classes"),
    Bench("coco_object", "coco_stuff164k/images/val2017", "coco_stuff164k/annotations/val2017",
          ".jpg", "_instanceTrainIds.png", 5000, (0, 80), note="80 things + background"),
    Bench("ade20k", "ade/ADEChallengeData2016/images/validation",
          "ade/ADEChallengeData2016/annotations/validation",
          ".jpg", ".png", 2000, (0, 150), note="150 classes; 0 = ignore (reduce_zero_label)"),
    Bench("cityscapes", "cityscapes/leftImg8bit/val", "cityscapes/gtFine/val",
          "_leftImg8bit.png", "_gtFine_labelTrainIds.png", 500, (0, 18), recursive=True,
          note="19 classes"),
]


def list_ids(root: Path, suffix: str, recursive: bool):
    if not root.is_dir():
        return None
    pattern = f"**/*{suffix}" if recursive else f"*{suffix}"
    ids = {}
    for p in root.glob(pattern):
        rel = p.relative_to(root).as_posix()
        ids[rel[: -len(suffix)]] = p
    return ids


def colorize(mask: np.ndarray) -> Image.Image:
    rng = np.random.default_rng(0)
    pal = rng.integers(0, 255, size=(256, 3), dtype=np.uint8)
    pal[255] = 0  # ignore = black
    return Image.fromarray(pal[mask])


def check(b: Bench, data: Path, n_sample: int, viz: Path, seed: int):
    errors, info = [], []
    imgs = list_ids(data / b.img_dir, b.img_suffix, b.recursive)
    anns = list_ids(data / b.ann_dir, b.ann_suffix, b.recursive)
    if imgs is None:
        return [f"missing image dir {b.img_dir}"], info
    if anns is None:
        return [f"missing annotation dir {b.ann_dir}"], info

    if b.split_file:
        sf = data / b.split_file
        if not sf.is_file():
            return [f"missing split file {b.split_file}"], info
        ids = [l.strip() for l in sf.read_text().splitlines() if l.strip()]
        no_img = [i for i in ids if i not in imgs]
        no_ann = [i for i in ids if i not in anns]
        if no_img:
            errors.append(f"{len(no_img)} ids in split file have no image (e.g. {no_img[0]})")
        if no_ann:
            errors.append(f"{len(no_ann)} ids in split file have no annotation (e.g. {no_ann[0]})")
    else:
        ids = sorted(imgs)
        extra = sorted(set(anns) - set(imgs))
        missing = sorted(set(imgs) - set(anns))
        if missing:
            errors.append(f"{len(missing)} images have no annotation (e.g. {missing[0]})")
        if extra:
            errors.append(f"{len(extra)} annotations have no image (e.g. {extra[0]})")

    if len(ids) != b.expected:
        errors.append(f"found {len(ids)} val images, expected {b.expected}")
    info.append(f"{len(ids)} images")

    usable = [i for i in ids if i in imgs and i in anns]
    rng = random.Random(seed)
    sample = usable if n_sample <= 0 else rng.sample(usable, min(n_sample, len(usable)))
    lo, hi = b.valid
    seen = set()
    bad = 0
    for i in sample:
        m = np.array(Image.open(anns[i]))
        if m.ndim != 2:
            errors.append(f"mask {anns[i].name} has shape {m.shape}, expected 2-D label ids")
            break
        with Image.open(imgs[i]) as im:
            if im.size != (m.shape[1], m.shape[0]):
                bad += 1
        u = np.unique(m)
        seen.update(u.tolist())
        out = u[(u != 255) & ((u < lo) | (u > hi))]
        if out.size:
            errors.append(f"mask {anns[i].name} has labels outside [{lo},{hi}]: {out[:10].tolist()}")
            break
    if bad:
        errors.append(f"{bad}/{len(sample)} sampled image/mask pairs differ in size")
    valid_seen = sorted(v for v in seen if v != 255)
    if valid_seen:
        info.append(f"labels {min(valid_seen)}..{max(valid_seen)} in {len(sample)} masks "
                    f"({len(valid_seen)} distinct{', +255' if 255 in seen else ''})")

    if viz and usable:
        out_dir = viz / b.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, i in enumerate(random.Random(seed + 1).sample(usable, min(5, len(usable)))):
            im = Image.open(imgs[i]).convert("RGB")
            m = colorize(np.array(Image.open(anns[i])))
            w, h = im.size
            canvas = Image.new("RGB", (w * 2, h))
            canvas.paste(im, (0, 0))
            canvas.paste(m.resize((w, h), Image.NEAREST), (w, 0))
            canvas.thumbnail((1200, 600))
            canvas.save(out_dir / f"{k}_{Path(i).name}.jpg", quality=85)
        info.append(f"viz -> {out_dir}")
    return errors, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="dataset root ($PROJ/data)")
    ap.add_argument("--only", nargs="*", help="subset of: " + " ".join(b.name for b in BENCHES))
    ap.add_argument("--sample", type=int, default=200, help="masks to scan for label range per benchmark")
    ap.add_argument("--full", action="store_true", help="scan every mask (slower, use in the batch job)")
    ap.add_argument("--viz", type=Path, help="folder for 5 image/mask previews per benchmark")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    benches = [b for b in BENCHES if not args.only or b.name in args.only]
    failed = 0
    for b in benches:
        errors, info = check(b, args.data, 0 if args.full else args.sample, args.viz, args.seed)
        status = "FAIL" if errors else "OK  "
        failed += bool(errors)
        print(f"[{status}] {b.name:12s} {'; '.join(info)}   ({b.note})")
        for e in errors:
            print(f"         - {e}")
    print(f"\n{len(benches) - failed}/{len(benches)} benchmarks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
