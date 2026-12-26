#!/usr/bin/env python
"""Diagnostic: does the estimator's training target (correct pixels, dcorrect) agree with mIoU?

Per-image entropy top-k at a realised 30 % of windows on the 8 val sets: its share of the summed dcorrect (val gain
logs) next to its real mIoU gain share (results/phase6/share_at_rate0.3.json). A gap means that a selector can be
useful for mIoU in a way the pixel-count target does not reward. Diagnosis only: nothing is chosen from this.

    python analysis/proxy_vs_miou.py   ->  results/proxy_vs_miou.json
"""
import json

import numpy as np
import csv
from hybrid_select import R, B

real = json.load(open(R / "phase6/share_at_rate0.3.json"))["gate"]
key = next(k for k in real if "entropy" in k and "image" in k)
out = {}
for ds, miou in real[key]["per_dataset"].items():
    rows = [r for p in sorted((R / "phase6").glob(f"val_{ds}_[0-9]")) for r in csv.DictReader(open(p / "windows.csv"))]
    _, img = np.unique([r["name"] for r in rows], return_inverse=True)
    ent, gain = (np.array([float(r[c]) for r in rows]) for c in ("f_entropy", "dcorrect"))
    n = np.bincount(img)
    order = np.lexsort((-ent, img))
    rank = np.empty(len(img))
    rank[order] = np.arange(len(img)) - np.r_[0, np.cumsum(n)[:-1]][img[order]]
    x, y = [0.0], [0.0]
    for b in np.arange(0.02, 1.001, 0.02):
        m = rank < np.ceil(b * n[img] - 1e-9)
        x.append(m.mean()), y.append(gain[m].sum() / gain.sum())
    out[ds] = {"images": len(n), "pixel_share": round(float(np.interp(B, x, y)), 3), "miou_share": miou}
    print(f"{ds:12} images {len(n):5}  pixel share {out[ds]['pixel_share']:.3f}   mIoU share {miou:.3f}")
out["mean"] = {k: round(float(np.mean([v[k] for v in out.values()])), 3) for k in ("pixel_share", "miou_share")}
print("mean", out["mean"])
(R / "proxy_vs_miou.json").write_text(json.dumps(out, indent=1) + "\n")
