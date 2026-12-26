#!/usr/bin/env python
"""Hybrid selector, step 1: choose its two settings on held-out TRAINING images only (no benchmark val image).

    s(window) = z(g) - lam * mean over the image of z(g) + w * r(window)
g = GRACE score, r = the window's entropy rank inside its image, in [-0.5, 0.5] (0 for one-window images).
lam = 0, w = 0 is plain GRACE. lam > 0 moves budget toward images GRACE scores low; w > 0 adds within-image entropy.
Both terms use only numbers the cheap pass already produces.

Sets (saved scores, nothing is trained here):
  coco        oracle_coco, COCO-trained estimator (in-domain)
  ade_shift   oracle_ade, the same COCO-trained estimator (dataset shift, the case the label-free claim is about)
Metric: share of the summed true gain (dcorrect) at 30 % of windows. This is a pixel-count proxy, not mIoU, so the
chosen setting still has to be confirmed by full mIoU runs.
Rule, fixed before looking: highest mean share over the sets allowed for a target; adopt only if the paired image
bootstrap CI of hybrid - GRACE is above 0. A COCO target may only use ade_shift, an ADE20K target only coco.

The idea itself was motivated by the Phase 6 val results (entropy was strong where GRACE was weak), so any gain on
those benchmarks must be reported as a follow-up experiment, not as a pre-planned one.

    python analysis/hybrid_select.py   ->  results/hybrid_select.json
"""
import csv
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
LAMS, WS = (0.0, 0.25, 0.5, 0.75, 1.0), (0.0, 0.25, 0.5, 1.0, 2.0)
SETS = {"coco": "oracle_coco", "ade_shift": "oracle_ade"}
B, BOOT = 0.3, 500


def load(name):
    with open(R / f"phase4/{name}/windows.csv") as f:
        win = list(csv.DictReader(f))
    with open(R / f"phase4/models_nodis/scores_{name}.csv") as f:
        sc = {(r["name"], r["win"]): float(r["gbt_reg_emb"]) for r in csv.DictReader(f)}
    assert len(sc) == len(win)
    _, img = np.unique([r["name"] for r in win], return_inverse=True)
    g = np.array([sc[r["name"], r["win"]] for r in win])
    ent = np.array([float(r["f_entropy"]) for r in win])
    n = np.bincount(img)
    order = np.lexsort((ent, img))
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    pos = np.empty(len(img))
    pos[order] = np.arange(len(img)) - start[img[order]]          # 0 = least uncertain window of the image
    k = n[img]
    z = (g - g.mean()) / g.std()
    return {"img": img, "n": n, "z": z, "mean": (np.bincount(img, z) / n)[img],
            "r": np.where(k > 1, pos / np.maximum(k - 1, 1) - 0.5, 0.0), "desc": k - 1 - pos, "k": k,
            "gain": np.array([float(r["dcorrect"]) for r in win])}


def global_share(score, d, mult):
    """Gain share at budget B; mult = how often each window's image occurs in the resample."""
    o = np.argsort(-score, kind="stable")
    x, y = np.cumsum(mult[o]) / mult.sum(), np.cumsum((mult * d["gain"])[o]) / (mult * d["gain"]).sum()
    return float(np.interp(B, np.r_[0, x], np.r_[0, y]))


def entropy_per_image(d, mult):
    """Per-image entropy top-k (rounded up, as in grace/policies.py), interpolated at a realised rate of B."""
    x, y, tot = [0.0], [0.0], (mult * d["gain"]).sum()
    for b in np.arange(0.02, 1.001, 0.02):
        m = d["desc"] < np.ceil(b * d["k"] - 1e-9)
        x.append(mult[m].sum() / mult.sum()), y.append((mult * d["gain"])[m].sum() / tot)
    return float(np.interp(B, x, y))


def main():
    D = {s: load(n) for s, n in SETS.items()}
    grid = [(l, w) for l in LAMS for w in WS]
    hyb = lambda d, l, w: d["z"] - l * d["mean"] + w * d["r"]
    share = {s: {c: global_share(hyb(d, *c), d, np.ones(len(d["z"]))) for c in grid} for s, d in D.items()}
    pick = lambda sets: max(grid, key=lambda c: np.mean([share[s][c] for s in sets]))
    targets = {"voc, context, city": ("coco", "ade_shift"), "coco": ("ade_shift",), "ade": ("coco",)}
    chosen = {t: pick(s) for t, s in targets.items()}
    rng = np.random.default_rng(0)
    out = {"budget": B, "chosen": {t: dict(zip(("lam", "w"), c)) for t, c in chosen.items()}, "sets": {}}
    for s, d in D.items():
        cs = sorted(set(chosen.values()))
        diff = {f"hybrid{c} - GRACE": [] for c in cs}
        diff["GRACE - entropy per-image"] = []
        for _ in range(BOOT):
            m = np.bincount(rng.integers(0, len(d["n"]), len(d["n"])), minlength=len(d["n"]))[d["img"]].astype(float)
            base = global_share(d["z"], d, m)
            for c in cs:
                diff[f"hybrid{c} - GRACE"].append(global_share(hyb(d, *c), d, m) - base)
            diff["GRACE - entropy per-image"].append(base - entropy_per_image(d, m))
        out["sets"][s] = {
            "images": len(d["n"]), "windows": len(d["z"]), "windows_per_image": round(float(d["n"].mean()), 2),
            "GRACE": round(share[s][0.0, 0.0], 4), "entropy per-image": round(entropy_per_image(d, np.ones(len(d["z"]))), 4),
            "grid": {f"lam={l},w={w}": round(v, 4) for (l, w), v in share[s].items()},
            "ci95": {k: [round(float(np.percentile(v, q)), 4) for q in (2.5, 97.5)] for k, v in diff.items()}}
        print(f"\n{s}: GRACE {out['sets'][s]['GRACE']}, entropy per-image {out['sets'][s]['entropy per-image']}"
              f"\n  lam \\ w " + "".join(f"{w:8}" for w in WS))
        for l in LAMS:
            print(f"  {l:7} " + "".join(f"{share[s][l, w]:8.3f}" for w in WS))
        print("  ", out["sets"][s]["ci95"])
    print("\nchosen", out["chosen"])
    (R / "hybrid_select.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
