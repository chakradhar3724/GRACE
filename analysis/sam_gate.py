#!/usr/bin/env python
"""Thesis SAM study: does the GRACE score, trained only to predict DINO-refinement gains, also tell which images
benefit from a different expensive step, Trident's SAM refinement?

Input: <runs>/<dataset>/sam_study.npz from slurm/jobs/thesis_sam.txt (per image: class areas of the cheap head and
of cheap + SAM, GRACE score = mean of the label-free LODO estimator's window scores, mean window entropy, SAM time).
mIoU is recomputed from summed areas (mmseg IoUMetric: IoU = intersect / union per class, nan-mean), so any subset of
images can be "refined" offline. An image-level gate refines the top share b of images by its score.

Selectors: GRACE (mean window score), GRACE-max (max window score), entropy (mean window entropy), random
(expected value), oracle (images ranked by their true gain in correct pixels). Gain share at budget b =
(mIoU_b - mIoU_cheap) / (mIoU_all - mIoU_cheap). CIs: paired bootstrap over images (1000 resamples).

    python analysis/sam_gate.py --runs <dir>  ->  results/thesis_sam.json, analysis/figures/thesis_sam_gate.png
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASETS = ("voc21", "voc20", "context60", "context59", "coco_stuff", "coco_object", "ade20k", "cityscapes")
NAMES = dict(zip(DATASETS, ("VOC21", "VOC20", "Context60", "Context59", "COCO-Stuff", "COCO-Object", "ADE20K",
                            "Cityscapes")))
BUDGETS = (0.1, 0.2, 0.3, 0.5)
SELECTORS = ("oracle", "GRACE", "GRACE-max", "entropy", "random")


def miou(areas):
    """areas (4, C) summed: intersect, union, pred, label."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.nanmean(areas[0] / areas[1])) * 100


def mixed(cheap, sam, sel):
    """Total areas when the images in boolean mask sel are refined."""
    return cheap.sum(0) + (sam[sel] - cheap[sel]).sum(0)


def topk(score, b):
    k = int(round(b * len(score)))
    m = np.zeros(len(score), bool)
    m[np.argsort(-score, kind="stable")[:k]] = True
    return m


def shares(d, idx, rng, n_random=20, budgets=BUDGETS):
    cheap, sam = d["area_cheap"][idx], d["area_sam"][idx]
    m0, m1 = miou(cheap.sum(0)), miou(sam.sum(0))
    span = m1 - m0
    scores = {"oracle": (sam[:, 0] - cheap[:, 0]).sum(1).astype(float), "GRACE": d["score"][idx],
              "GRACE-max": d["score_max"][idx], "entropy": d["entropy"][idx]}
    out = {}
    for b in budgets:
        r = {k: (miou(mixed(cheap, sam, topk(s, b))) - m0) / span for k, s in scores.items()}
        r["random"] = float(np.mean([(miou(mixed(cheap, sam, topk(rng.random(len(idx)), b))) - m0) / span
                                     for _ in range(n_random)]))
        out[str(b)] = r
    return m0, m1, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for ds in DATASETS:
        f = Path(a.runs) / ds / "sam_study.npz"
        if not f.exists():
            print("missing", f)
            continue
        d = dict(np.load(f))
        n = len(d["score"])
        m0, m1, sh = shares(d, np.arange(n), rng, 200)
        boot = {"GRACE - entropy": [], "GRACE - random": [], "GRACE": []}
        for _ in range(a.boot):
            idx = rng.integers(0, n, n)
            _, _, s = shares(d, idx, rng, budgets=(0.3,))
            s = s["0.3"]
            boot["GRACE"].append(s["GRACE"])
            boot["GRACE - entropy"].append(s["GRACE"] - s["entropy"])
            boot["GRACE - random"].append(s["GRACE"] - s["random"])
        ci = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
              for k, v in boot.items()}
        sam_ms = d["sam_ms"][5:] if n > 20 else d["sam_ms"]
        res[ds] = {"images": n, "mIoU_cheap": round(m0, 2), "mIoU_sam_all": round(m1, 2),
                   "share": {b: {k: round(v, 3) for k, v in r.items()} for b, r in sh.items()}, "ci@0.3": ci,
                   "sam_ms_mean": round(float(sam_ms.mean()), 1),
                   "images_hurt_by_sam": round(float(((d["area_sam"][:, 0] - d["area_cheap"][:, 0]).sum(1) < 0).mean()), 3)}
        print(ds, res[ds]["mIoU_cheap"], "->", res[ds]["mIoU_sam_all"], res[ds]["share"]["0.3"], ci)
    sets = list(res)
    res["mean"] = {b: {k: round(float(np.mean([res[s]["share"][b][k] for s in sets])), 3) for k in SELECTORS}
                   for b in map(str, BUDGETS)}
    (REPO / "results" / "thesis_sam.json").write_text(json.dumps(res, indent=1))
    print("mean", res["mean"])
    plot(res, sets)


def plot(res, sets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"oracle": "#888888", "GRACE": "#1f6fb4", "GRACE-max": "#7aaedc", "entropy": "#d9822b", "random": "#555555"}
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
    for ax, ds in zip(axes.flat, sets):
        r = res[ds]
        x = [0] + list(BUDGETS) + [1]
        for k in SELECTORS:
            y = [0] + [r["share"][str(b)][k] for b in BUDGETS] + [1]
            ax.plot(x, y, marker="o", ms=3, color=cols[k], label=k, ls="--" if k in ("oracle", "random") else "-")
        ax.set_title(f"{NAMES[ds]}: {r['mIoU_cheap']:.1f} → {r['mIoU_sam_all']:.1f} mIoU", fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("share of images refined with SAM")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of the SAM gain kept")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Image-level gate for Trident's SAM refinement (estimator trained on DINO gains, never on SAM)")
    fig.tight_layout()
    fig.savefig(REPO / "analysis" / "figures" / "thesis_sam_gate.png", dpi=160)


if __name__ == "__main__":
    main()
