#!/usr/bin/env python
"""Phase 6e: CLIP-DINOiser (Wysoczanska et al., ECCV 2024) as an external baseline on the GRACE cost/accuracy plane.

CLIP-DINOiser runs with its own published protocol (short side 448, slide 448 / stride 224, FOUND background filter on
VOC21 / COCO-Object) via eval/run_eval.py --method clipdinoiser; GRACE runs keep the Phase 6 protocol. Both are scored
on the same val images in the same order, so a paired image bootstrap of the mIoU difference is valid.

Reads results/phase6/runs/dinoiser/<ds>/clipdinoiser/{metrics.json, perimage.npz},
      results/phase6/runs/ci/<ds>/<run>/perimage.npz, results/phase6/runs/flops/<ds>/<run>/metrics.json,
      results/phase6/flops.json, results/phase6/summary.csv (GRACE latency).
Writes results/phase6/dinoiser.json and analysis/figures/phase6e_dinoiser.png.

    python analysis/phase6e_dinoiser.py [--boot 2000]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

R = Path("results/phase6/runs")
FIG = Path(__file__).resolve().parent / "figures"
DS = ["voc21", "voc20", "context60", "context59", "coco_stuff", "coco_object", "ade20k", "cityscapes"]
# Table 1 of the CLIP-DINOiser paper (no post-processing), for the reproduction check
PAPER = {"voc21": 62.1, "voc20": 80.9, "context60": 32.4, "context59": 35.9, "coco_stuff": 24.6,
         "coco_object": 34.8, "ade20k": 20.0, "cityscapes": 31.7}
GRACE = {"cheap head": "none", "uniform B/16": "b16all", "gate @30%": "online_0.3",
         "cascade @30%": "cascade_online_0.3", "uniform B/8": "all"}
FLOPKEY = {"none": "cheap_head", "b16all": "uniform_B16", "online_0.3": "gate_B8@0.3",
           "cascade_online_0.3": "cascade@0.3", "all": "uniform_B8"}


def miou(W, inter, union):
    i, u = W @ inter, W @ union
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(u > 0, i / u, np.nan), 1) * 100


def ci(x, point):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {"point": round(float(point), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    flops = json.loads(Path("results/phase6/flops.json").read_text())
    ms = {(r["dataset"], r["run"]): float(r["ms"]) for r in csv.DictReader(open("results/phase6/summary.csv"))
          if r["ms"]}
    out = {"boot": a.boot, "datasets": {}}
    for ds in DS:
        dm = json.loads((R / "dinoiser" / ds / "clipdinoiser" / "metrics.json").read_text())
        df = json.loads((R / "flops" / ds / "clipdinoiser" / "metrics.json").read_text())
        dn = np.load(R / "dinoiser" / ds / "clipdinoiser" / "perimage.npz")
        N = len(dn["names"])
        W = np.vstack([np.ones(N), rng.multinomial(N, np.full(N, 1 / N), size=a.boot)]).astype(np.float64)
        md, bd = miou(W, dn["inter"], dn["union"]), miou(W, dn["binter"], dn["bunion"])
        assert abs(md[0] - dm["metrics"]["mIoU"]) < 0.05, (ds, md[0], dm["metrics"]["mIoU"])
        d = {"clipdinoiser": {"mIoU": round(float(md[0]), 2), "paper_mIoU": PAPER[ds], "bIoU": round(float(bd[0]), 2),
                              "gflops": round(df["gflops"]["mean"], 1), "ms_median": dm["forward_ms"]["median"],
                              "gpu": dm["gpu"]},
             "grace": {}}
        for lab, run in GRACE.items():
            g = np.load(R / "ci" / ds / run / "perimage.npz")
            assert (g["names"] == dn["names"]).all(), f"{ds}/{run}: image order differs"
            mg, bg = miou(W, g["inter"], g["union"]), miou(W, g["binter"], g["bunion"])
            diff = mg - md
            d["grace"][lab] = {"run": run, "mIoU": round(float(mg[0]), 2), "bIoU": round(float(bg[0]), 2),
                               "gflops": flops[ds][FLOPKEY[run]], "ms": ms.get((ds, run)),
                               "mIoU_minus_dinoiser": dict(ci(diff[1:], diff[0]),
                                                           p_le0=round(float(np.mean(diff[1:] <= 0)), 4)),
                               "bIoU_minus_dinoiser": ci(bg[1:] - bd[1:], bg[0] - bd[0])}
        out["datasets"][ds] = d
        c = d["grace"]
        print(f"{ds:12s} DINOiser {d['clipdinoiser']['mIoU']:5.2f} (paper {PAPER[ds]}) {d['clipdinoiser']['gflops']:6.1f}GF |"
              + " ".join(f" {k}: {v['mIoU']:5.2f} {v['gflops']:6.1f}GF d={v['mIoU_minus_dinoiser']['point']:+.2f}"
                         f"[{v['mIoU_minus_dinoiser']['lo']:+.2f},{v['mIoU_minus_dinoiser']['hi']:+.2f}]"
                         for k, v in c.items()))
    mean = {"clipdinoiser": round(float(np.mean([out["datasets"][d]["clipdinoiser"]["mIoU"] for d in DS])), 2)}
    for lab in GRACE:
        mean[lab] = round(float(np.mean([out["datasets"][d]["grace"][lab]["mIoU"] for d in DS])), 2)
    out["mean_mIoU"] = mean
    print("mean mIoU", mean)
    Path("results/phase6/dinoiser.json").write_text(json.dumps(out, indent=1) + "\n")
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    col = {"cheap head": "#9ca3af", "uniform B/16": "#60a5fa", "gate @30%": "#16a34a", "cascade @30%": "#065f46",
           "uniform B/8": "#1e3a8a"}
    for ax, ds in zip(axes.flat, DS):
        d = out["datasets"][ds]
        for lab, v in d["grace"].items():
            ax.plot(v["gflops"], v["mIoU"], "o", color=col[lab], ms=7, label=lab)
        ax.plot(d["clipdinoiser"]["gflops"], d["clipdinoiser"]["mIoU"], "*", color="#dc2626", ms=14,
                label="CLIP-DINOiser")
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("GFLOPs / image")
        ax.set_ylabel("mIoU")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Phase 6e: CLIP-DINOiser (own protocol, 448 short side) vs GRACE operating points", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "phase6e_dinoiser.png", dpi=130)


if __name__ == "__main__":
    main()
