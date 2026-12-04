#!/usr/bin/env python
"""Phase 5b: ADE20K estimator with more labelled ADE images (splits/ade20k_extra{,2}.txt, 19,210 train images
disjoint from oracle_ade20k). Laptop.

Test set: oracle_ade (the 1,000 images every earlier ADE number used), never trained on.
  1. learning curve: MLP (deployed) and GBT trained on 1k / 2k / 5k / 10k / 19.2k extra images, scored on oracle_ade
The deployed estimator is exported by estimator/export_v2.py. Writes <out>/ade_extra.json.

    python estimator/ade_extra.py results/phase4 --out results/phase5/estimators
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load, mlp, mlp_predict, gbt, gbt_predict  # noqa: E402
from export import DROP, feats, report, save  # noqa: E402

SIZES = (1000, 2000, 5000, 10000, 19210)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R, out = Path(a.root), Path(a.out)
    ex = load(sorted(R.glob("ade_extra*_*")), DROP)
    te = load([R / "oracle_ade"], DROP)
    assert ex["names"] == te["names"]
    names = np.array([k[0] for k in ex["keys"]])
    imgs = sorted(set(names))
    print(f"extra: {len(imgs)} images, {len(names)} windows; test oracle_ade: {len(te['keys'])} windows", flush=True)
    rank = {n: zlib.crc32(n.encode()) for n in imgs}                 # fixed nested subsets
    order = sorted(imgs, key=rank.get)
    inner = np.array([zlib.crc32(("v" + n).encode()) % 10 == 0 for n in names])   # epoch selection
    F, y, Ft = feats(ex), ex["dcorrect"], feats(te)
    res = {"test": "oracle_ade (1,000 ADE20K train images, held out)",
           "reference": {"entropy": report(te["entropy"], te), "oracle": report(te["dcorrect"], te)},
           "curve": {}}
    for n in SIZES:
        if n > len(order):
            continue
        use = np.isin(names, order[:n])
        r = {}
        mm = mlp("reg", F[use & ~inner], y[use & ~inner], F[use & inner], y[use & inner])
        r["mlp"] = report(mlp_predict(mm, Ft), te)
        try:
            gm = gbt("reg", F[use & ~inner], y[use & ~inner], F[use & inner], y[use & inner])
            r["gbt"] = report(gbt_predict(gm, Ft), te)
        except ImportError:
            pass
        res["curve"][n] = r
        print(n, r, flush=True)
    (out / "ade_extra.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
