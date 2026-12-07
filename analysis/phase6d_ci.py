#!/usr/bin/env python
"""Phase 6d: bootstrap confidence intervals and paired tests over images, plus Boundary IoU.

Reads results/phase6/runs/ci/<dataset>/<run>/{metrics.json, perimage.npz} (eval/run_eval.py --perimage, copied from
CCR outputs/phase6_ci). All runs of a dataset hold the same images in the same order, so one bootstrap resample of
images is applied to every run (paired). mIoU and bIoU are recomputed from summed per-class areas, as mmseg does.

Gain share at an equal realised refine rate of 30 %: each policy's (refine rate, share) points with (0, 0), (1, 1)
are linearly interpolated at 0.3 (rates fixed at the full-set values).
  gate    = cheap head (none) -> B/8 (all);  cascade = B/16 everywhere (b16all) -> B/8 (all)
Policies: online = GRACE, online threshold (non-transductive); ptentropy = per-image top-k entropy; random.

Writes results/phase6/ci_summary.json and analysis/figures/phase6d_ci.png.

    python analysis/phase6d_ci.py [--boot 2000]
"""
import argparse
import json
from pathlib import Path

import numpy as np

R = Path("results/phase6/runs/ci")
FIG = Path(__file__).resolve().parent / "figures"
DS = ["voc21", "voc20", "context60", "context59", "coco_stuff", "coco_object", "ade20k", "cityscapes"]
BUD = ["0.1", "0.2", "0.3", "0.5"]
SETUPS = {"gate": ("none", "all", {"GRACE online": "online_", "entropy per-image": "ptentropy_",
                                   "random": "grandom_"}),
          "cascade": ("b16all", "all", {"GRACE online": "cascade_online_", "entropy per-image": "cascade_ptentropy_",
                                        "random": "cascade_random_"})}


def miou(W, inter, union):
    """W: (B, N) image weights; inter, union: (N, C) -> (B,) mean IoU in %, classes with zero union ignored."""
    i, u = W @ inter, W @ union
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(u > 0, i / u, np.nan), 1) * 100


def ci(x, point):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {"point": round(float(point), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def share_at(rates, m_start, m_end, m_runs, at=0.3):
    """m_*: (B,) arrays (row 0 = full set). Interpolated gain share at refine rate `at` per sample."""
    out = np.empty(len(m_start))
    order = np.argsort(rates)
    r = np.concatenate([[0.0], np.asarray(rates)[order], [1.0]])
    for k in range(len(m_start)):
        sh = [(m_runs[j][k] - m_start[k]) / (m_end[k] - m_start[k]) for j in order]
        out[k] = np.interp(at, r, np.concatenate([[0.0], sh, [1.0]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {"boot": a.boot, "datasets": {}}
    dist = {s: {} for s in SETUPS}                     # setup -> policy -> list over datasets of (B+1,) share samples
    bdist = {s: {} for s in SETUPS}
    for ds in DS:
        runs = {}
        for f in sorted((R / ds).glob("*/perimage.npz")):
            m = json.loads((f.parent / "metrics.json").read_text())
            if m.get("limit"):
                continue
            runs[f.parent.name] = (np.load(f), m)
        if not runs:
            print(ds, "no runs yet")
            continue
        names = runs["none"][0]["names"]
        assert all((v[0]["names"] == names).all() for v in runs.values()), f"{ds}: image order differs"
        N = len(names)
        W = np.vstack([np.ones(N), rng.multinomial(N, np.full(N, 1 / N), size=a.boot)]).astype(np.float64)
        mi = {k: miou(W, v[0]["inter"], v[0]["union"]) for k, v in runs.items()}
        bi = {k: miou(W, v[0]["binter"], v[0]["bunion"]) for k, v in runs.items()}
        rate = {k: v[1]["refine_rate"] for k, v in runs.items()}
        d = {"images": N, "check_mIoU_vs_mmseg": {k: [round(float(mi[k][0]), 2), runs[k][1]["metrics"]["mIoU"]]
                                                 for k in ("none", "all")},
             "mIoU": {k: ci(mi[k][1:], mi[k][0]) for k in ("none", "b16all", "all", "online_0.3",
                                                           "cascade_online_0.3") if k in mi},
             "bIoU": {k: ci(bi[k][1:], bi[k][0]) for k in ("none", "b16all", "all", "online_0.3",
                                                           "cascade_online_0.3") if k in bi},
             "share@0.3": {}, "boundary_share@0.3": {}, "paired": {}}
        for setup, (st, en, pols) in SETUPS.items():
            sh, bsh = {}, {}
            for pol, pre in pols.items():
                ks = [pre + b for b in BUD if pre + b in mi]
                if len(ks) < len(BUD) or st not in mi:
                    continue
                sh[pol] = share_at([rate[k] for k in ks], mi[st], mi[en], [mi[k] for k in ks])
                bsh[pol] = share_at([rate[k] for k in ks], bi[st], bi[en], [bi[k] for k in ks])
                dist[setup].setdefault(pol, []).append(sh[pol])
                bdist[setup].setdefault(pol, []).append(bsh[pol])
            d["share@0.3"][setup] = {p: ci(v[1:], v[0]) for p, v in sh.items()}
            d["boundary_share@0.3"][setup] = {p: ci(v[1:], v[0]) for p, v in bsh.items()}
            g = sh.get("GRACE online")
            if g is not None:
                d["paired"][setup] = {f"GRACE online - {p}": dict(ci(g[1:] - v[1:], g[0] - v[0]),
                                                                  p_one_sided=round(float(np.mean(g[1:] - v[1:] <= 0)), 4))
                                      for p, v in sh.items() if p != "GRACE online"}
        res["datasets"][ds] = d
        print(ds, json.dumps(d["paired"]))
    # mean over datasets: datasets resampled independently, so the per-dataset samples are averaged index by index
    res["mean_over_datasets"] = {}
    for setup in SETUPS:
        pol = {p: np.mean(v, 0) for p, v in dist[setup].items() if len(v) == len(DS)}
        bpol = {p: np.mean(v, 0) for p, v in bdist[setup].items() if len(v) == len(DS)}
        if "GRACE online" not in pol:
            continue
        g = pol["GRACE online"]
        res["mean_over_datasets"][setup] = {
            "share@0.3": {p: ci(v[1:], v[0]) for p, v in pol.items()},
            "boundary_share@0.3": {p: ci(v[1:], v[0]) for p, v in bpol.items()},
            "paired": {f"GRACE online - {p}": dict(ci(g[1:] - v[1:], g[0] - v[0]),
                                                   p_one_sided=round(float(np.mean(g[1:] - v[1:] <= 0)), 4))
                       for p, v in pol.items() if p != "GRACE online"}}
    Path("results/phase6/ci_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["mean_over_datasets"], indent=1))
    plot(res)


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    rows = [d for d in DS if d in res["datasets"]] + ["mean"]
    for ax, setup in zip(axes, SETUPS):
        for j, (p, c) in enumerate((("entropy per-image", "#d97706"), ("random", "#6b7280"))):
            key = f"GRACE online - {p}"
            for i, ds in enumerate(rows):
                if ds == "mean":
                    v = res["mean_over_datasets"].get(setup, {}).get("paired", {}).get(key)
                else:
                    v = res["datasets"][ds]["paired"].get(setup, {}).get(key)
                if not v:
                    continue
                y = i + (j - 0.5) * 0.3
                ax.errorbar(v["point"], y, xerr=[[v["point"] - v["lo"]], [v["hi"] - v["point"]]], fmt="o",
                            color=c, ms=5 if ds != "mean" else 8, capsize=3, label=f"vs {p}" if i == 0 else None)
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows)
        ax.invert_yaxis()
        ax.set_xlabel("difference in gain share at 30 % refine rate (95 % bootstrap CI)")
        ax.set_title(f"{setup}: GRACE online minus baseline", fontsize=10)
        ax.grid(axis="x", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "phase6d_ci.png", dpi=130)


if __name__ == "__main__":
    main()
