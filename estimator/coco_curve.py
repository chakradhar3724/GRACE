#!/usr/bin/env python
"""Does the COCO-Stuff estimator still improve with more training images? Laptop.
MLP (deployed) and GBT on nested subsets of estimator_train (epoch / early stopping on estimator_val),
scored on oracle_coco (held out). If the curve is flat by 19k images, more COCO data will not help.

    python estimator/coco_curve.py results/phase4 --out results/phase5/coco_curve.json
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load, mlp, mlp_predict, gbt, gbt_predict  # noqa: E402
from export import DROP, feats, report  # noqa: E402

SIZES = (1000, 2500, 5000, 10000, 19000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Path(a.root)
    tr = load([R / f"est_train_{i}" for i in range(4)], DROP)
    va, te = load([R / "est_val"], DROP), load([R / "oracle_coco"], DROP)
    names = np.array([k[0] for k in tr["keys"]])
    order = sorted(set(names), key=lambda n: zlib.crc32(n.encode()))
    F, y, Fv, Ft = feats(tr), tr["dcorrect"], feats(va), feats(te)
    res = {}
    for n in SIZES:
        use = np.isin(names, order[:n])
        mm = mlp("reg", F[use], y[use], Fv, va["dcorrect"])
        gm = gbt("reg", F[use], y[use], Fv, va["dcorrect"])
        res[n] = {"windows": int(use.sum()), "mlp": report(mlp_predict(mm, Ft), te),
                  "gbt": report(gbt_predict(gm, Ft), te)}
        print(n, res[n], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
