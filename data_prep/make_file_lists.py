#!/usr/bin/env python
"""Make the fixed, seeded image lists used in Phases 3 and 4.

All lists are drawn from TRAIN splits, so no val (test) image is ever looked at
while designing or training the estimator:

  splits/oracle_coco_stuff.txt   1,000 COCO-Stuff train images  (Phase 3 oracle study)
  splits/oracle_ade20k.txt       1,000 ADE20K train images       (Phase 3 oracle study)
  splits/estimator_train.txt     ~95% of a 20,000-image COCO-Stuff train subset (Phase 4)
  splits/estimator_val.txt       ~5% of that subset, held out for estimator selection

Oracle and estimator lists never share an image. Lists hold image ids (file stems),
one per line, sorted. Commit the splits/ folder; rerunning with the same seed and
data gives identical files, and the script refuses to overwrite different ones.

    python data_prep/make_file_lists.py --data $DATA --out splits
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path


def stems(img_dir: Path, ann_dir: Path, img_suffix: str, ann_suffix: str):
    if not img_dir.is_dir() or not ann_dir.is_dir():
        sys.exit(f"missing {img_dir if not img_dir.is_dir() else ann_dir}")
    imgs = {p.name[: -len(img_suffix)] for p in img_dir.glob(f"*{img_suffix}")}
    anns = {p.name[: -len(ann_suffix)] for p in ann_dir.glob(f"*{ann_suffix}")}
    both = sorted(imgs & anns)
    if len(both) < len(imgs):
        print(f"  note: {len(imgs) - len(both)} images in {img_dir} have no annotation; skipped")
    return both


def write(path: Path, ids, force: bool):
    text = "\n".join(sorted(ids)) + "\n"
    if path.exists() and path.read_text() != text and not force:
        sys.exit(f"{path} exists with different content. Lists must stay fixed once committed; "
                 f"use --force only if you really mean to change them.")
    path.write_text(text)
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default="splits", type=Path)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-oracle", type=int, default=1000, help="oracle images per dataset")
    ap.add_argument("--n-estimator", type=int, default=20000, help="COCO-Stuff train images for the estimator")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    coco = stems(args.data / "coco_stuff164k/images/train2017",
                 args.data / "coco_stuff164k/annotations/train2017", ".jpg", "_labelTrainIds.png")
    ade = stems(args.data / "ade/ADEChallengeData2016/images/training",
                args.data / "ade/ADEChallengeData2016/annotations/training", ".jpg", ".png")
    need = args.n_oracle + args.n_estimator
    if len(coco) < need:
        sys.exit(f"COCO-Stuff train has {len(coco)} usable images, need {need}")
    if len(ade) < args.n_oracle:
        sys.exit(f"ADE20K train has {len(ade)} usable images, need {args.n_oracle}")

    # One shuffle of COCO train, sliced into disjoint parts: no image is in two lists.
    rng = random.Random(args.seed)
    coco_shuf = coco[:]
    rng.shuffle(coco_shuf)
    oracle_coco = coco_shuf[: args.n_oracle]
    est = coco_shuf[args.n_oracle: need]
    n_val = round(len(est) * args.val_frac)
    est_val, est_train = est[:n_val], est[n_val:]
    oracle_ade = random.Random(args.seed + 1).sample(ade, args.n_oracle)

    lists = {
        "oracle_coco_stuff.txt": oracle_coco,
        "oracle_ade20k.txt": oracle_ade,
        "estimator_train.txt": est_train,
        "estimator_val.txt": est_val,
    }
    assert not (set(oracle_coco) & set(est)), "oracle/estimator overlap"
    assert not (set(est_train) & set(est_val)), "estimator train/val overlap"

    meta = {"seed": args.seed, "coco_stuff_train_pool": len(coco), "ade20k_train_pool": len(ade), "files": {}}
    for name, ids in lists.items():
        h = write(args.out / name, ids, args.force)
        meta["files"][name] = {"n": len(ids), "sha1_10": h}
        print(f"  {name:24s} {len(ids):6d} images  sha1:{h}")
    (args.out / "README.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {len(lists)} lists to {args.out}/ (commit this folder)")


if __name__ == "__main__":
    main()
