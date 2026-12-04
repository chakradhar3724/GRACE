#!/usr/bin/env python
"""Phase 5: gated pipeline on full val (V100). Table + mIoU vs refine rate and vs per-image time.

    python analysis/phase5_plots.py results/phase5/runs results/phase5/runs_b
Writes results/phase5/summary.{csv,md} and analysis/figures/phase5_*.png. Families: GRACE final (estimators
coco_all / ade_all, all logged data, 5-network ensembles), GRACE v1 (first estimators), entropy, random.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOTS = [Path(r) for r in (sys.argv[1:] or ["results/phase5/runs", "results/phase5/runs_b"])]
FIG = Path(__file__).resolve().parent / "figures"
OUT = ROOTS[0].parent
STYLE = {"grace_final": ("#1f6feb", "o", "GRACE final (all data, ensemble)"),
         "grace": ("#93c5fd", "o", "GRACE v1 (first estimator)"), "gentropy": ("#d97706", "s", "entropy"),
         "grandom": ("#6b7280", "^", "random"), "grace_x": ("#dc2626", "x", "GRACE v1, COCO estimator on ADE")}


def family(ds, spec):
    if spec in ("none", "all"):
        return spec
    kind = spec.split(":")[0]
    if kind == "grace" and spec.split(":")[1].endswith("_all"):
        return "grace_final"
    if kind == "grace" and ds == "ade20k" and spec.split(":")[1] == "coco":
        return "grace_x"
    return kind


def main():
    rows = []
    for f in sorted(f for r in ROOTS for f in r.glob("*/*/metrics.json")):
        d = json.loads(f.read_text())
        rows.append({"dataset": d["dataset"], "refine": d["refine"], "family": family(d["dataset"], d["refine"]),
                     "budget": float(d["refine"].split(":")[-1]) if ":" in d["refine"] else None,
                     "rate": d["refine_rate"], "mIoU": d["metrics"]["mIoU"],
                     "ms_mean": d["forward_ms"]["mean"], "ms_median": d["forward_ms"]["median"],
                     "wall_s": d["wall_seconds"]})
    for r in rows:
        ref = {x["refine"]: x for x in rows if x["dataset"] == r["dataset"]}
        lo, hi = ref["none"], ref["all"]
        r["share"] = (r["mIoU"] - lo["mIoU"]) / (hi["mIoU"] - lo["mIoU"])
        r["speedup"] = hi["ms_mean"] / r["ms_mean"]
    keys = ["dataset", "refine", "budget", "rate", "mIoU", "share", "ms_mean", "ms_median", "speedup", "wall_s"]
    with open(OUT / "summary.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else (f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]))
                             for k in keys) + "\n")
    md = ["| dataset | refine | rate | mIoU | share of gain | ms/img (mean) | vs all |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['dataset']} | {r['refine']} | {r['rate']:.3f} | {r['mIoU']:.2f} | {r['share']:.2f} | "
           f"{r['ms_mean']:.1f} | {r['speedup']:.2f}x |" for r in rows]
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    FIG.mkdir(exist_ok=True)
    for ds in sorted({r["dataset"] for r in rows}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        R = [r for r in rows if r["dataset"] == ds]
        for ax, x, xl in ((axes[0], "rate", "share of windows refined"), (axes[1], "ms_mean", "mean ms per image (V100)")):
            for fam, (c, m, lab) in STYLE.items():
                pts = sorted((r[x], r["mIoU"]) for r in R if r["family"] == fam)
                if pts:
                    ax.plot(*zip(*pts), marker=m, color=c, label=lab)
            for fam, c in (("none", "#111827"), ("all", "#059669")):
                r = next(r for r in R if r["family"] == fam)
                ax.scatter([r[x]], [r["mIoU"]], color=c, marker="*", s=160, zorder=5, label=f"refine {fam}")
            ax.set_xlabel(xl)
            ax.set_ylabel("mIoU")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Phase 5 gated pipeline, {ds} val")
        fig.tight_layout()
        fig.savefig(FIG / f"phase5_{ds}.png", dpi=140)


if __name__ == "__main__":
    main()
