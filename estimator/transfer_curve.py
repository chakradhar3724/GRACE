#!/usr/bin/env python
"""Phase 4: how many labelled target-domain (ADE20K) images does the estimator need? Runs on a laptop.
5-fold by ADE image; within the 4 training folds keep only n images; out-of-fold scores on all folds.
    python estimator/transfer_curve.py results/phase4 --out results/phase4/transfer
"""
import argparse, json, sys, zlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transfer_exp import fit, score, DROP  # noqa: E402
from train import load  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--out", required=True); a = ap.parse_args()
R = Path(a.root)
tr = load([R / f"est_train_{i}" for i in range(4)], DROP); va = load([R / "est_val"], DROP); ad = load([R / "oracle_ade"], DROP)
f = lambda d: np.concatenate([d["X"], d["E"]], 1)
Ftr, Fva, Fad = f(tr), f(va), f(ad)
names = np.array([k[0] for k in ad["keys"]])
fold = np.array([zlib.crc32(n.encode()) % 5 for n in names])
res = {}
for mode in ("ade_only", "coco+ade_w16"):
    for n_img in ((100, 200, 400, 800) if mode == "ade_only" else (200, 800)):
        oof = np.zeros(len(names))
        for k in range(5):
            tk = fold != k
            keep_imgs = set(sorted(set(names[tk]), key=lambda i: zlib.crc32(("r" + i).encode()))[:n_img])   # fixed random subset
            sel = tk & np.isin(names, list(keep_imgs))
            if mode == "ade_only":
                inner = sel & (np.array([zlib.crc32(("v" + n).encode()) for n in names]) % 10 == 0)
                pr = fit(Fad[sel & ~inner], ad["dcorrect"][sel & ~inner], Fad[inner], ad["dcorrect"][inner])
            else:
                X = np.concatenate([Ftr, Fad[sel]]); y = np.concatenate([tr["dcorrect"], ad["dcorrect"][sel]])
                pr = fit(X, y, Fva, va["dcorrect"], np.concatenate([np.ones(len(Ftr)), np.full(sel.sum(), 16.0)]))
            oof[fold == k] = pr(Fad[fold == k])
        res[f"{mode}/{n_img}"] = score(oof, ad)
        print(mode, n_img, res[f"{mode}/{n_img}"], flush=True)
Path(a.out).mkdir(parents=True, exist_ok=True)
(Path(a.out) / "learning_curve.json").write_text(json.dumps(res, indent=1) + "\n")
