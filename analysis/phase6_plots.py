#!/usr/bin/env python
"""Phase 6 figures and tables: label-free GRACE on all 8 benchmarks, uniform cheaper refiners, and the cascade.

Reads results/phase6/runs/{gated,cheap,cascade,s224,srccal}/<dataset>/<run>/metrics.json (copied from CCR outputs/phase6*),
writes
  results/phase6/summary.csv                 one row per run: dataset, family, policy, budget, mIoU, ms, refine rate
  results/phase6/summary.json                gain share at 30 % per dataset and Pareto check
  analysis/figures/phase6_pareto.png         mIoU vs ms / image (V100) per dataset, every setup
  analysis/figures/phase6_share.png          share of the refinement gain kept at 30 %: GRACE vs entropy vs random

    python analysis/phase6_plots.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("results/phase6")
FIG = Path(__file__).resolve().parent / "figures"
DS = ["voc21", "voc20", "context60", "context59", "coco_stuff", "coco_object", "ade20k", "cityscapes"]
BUD = ["0.1", "0.2", "0.3", "0.5"]


def load():
    rows = []
    for fam in ("gated", "cheap", "cascade", "s224", "srccal"):
        for f in sorted((R / "runs" / fam).glob("*/*/metrics.json")):
            d = json.loads(f.read_text())
            if d.get("limit"):
                continue
            run = f.parent.name
            ds = f.parent.parent.name
            pol, bud = run, ""
            if run[-3:] in BUD:
                pol, bud = run[:-4], run[-3:]
            rows.append({"dataset": ds, "family": fam, "run": run, "policy": pol, "budget": bud,
                         "mIoU": d["metrics"]["mIoU"], "ms": round(d["forward_ms"]["mean"], 2),
                         "refine_rate": round(d["refine_rate"], 4)})
    return rows


def get(rows, ds, fam, run):
    for r in rows:
        if r["dataset"] == ds and r["family"] == fam and r["run"] == run:
            return r
    if fam == "cheap" and run == "all_dino_vitb16":           # B/16-all for the 4 datasets outside phase6_cheap
        return get(rows, ds, "cascade", "b16all")
    return None


def curve(rows, ds, fam, pol):
    pts = [get(rows, ds, fam, f"{pol}_{b}") for b in BUD]
    return [(p["ms"], p["mIoU"]) for p in pts if p]


def pareto(points):
    """points: {name: (ms, mIoU)} -> names on the lower-ms / higher-mIoU front"""
    return {n for n, (t, m) in points.items()
            if not any(t2 <= t and m2 >= m and (t2, m2) != (t, m) for t2, m2 in points.values())}


def main():
    rows = load()
    with open(R / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summ = {"gated_b8_share@0.3": {}, "cascade_share@0.3": {}, "pareto": {}}
    for ds in DS:
        none, b8 = get(rows, ds, "gated", "none"), get(rows, ds, "gated", "all")
        b16 = get(rows, ds, "cheap", "all_dino_vitb16")
        gap = b8["mIoU"] - none["mIoU"]
        summ["gated_b8_share@0.3"][ds] = {p: round((get(rows, ds, "gated", f"{q}_0.3")["mIoU"] - none["mIoU"]) / gap, 3)
                                         for p, q in (("grace", "grace_lodo"), ("entropy", "gentropy"),
                                                      ("random", "grandom"))}
        src = get(rows, ds, "srccal", "online_0.3")
        if src:   # non-transductive: threshold from test windows seen so far (phase 6c)
            summ["gated_b8_share@0.3"][ds]["grace_online"] = round((src["mIoU"] - none["mIoU"]) / gap, 3)
            summ.setdefault("srccal_rate@0.3", {})[ds] = {"gated": src["refine_rate"]}
        gap16 = b8["mIoU"] - b16["mIoU"]
        summ["cascade_share@0.3"][ds] = {p: round((get(rows, ds, "cascade", f"cascade_{q}_0.3")["mIoU"] - b16["mIoU"])
                                                  / gap16, 3)
                                         for p, q in (("grace_b16target", "grace16"), ("grace_b8target", "grace"),
                                                      ("entropy", "entropy"), ("random", "random"))}
        src = get(rows, ds, "srccal", "cascade_online_0.3")
        if src:
            summ["cascade_share@0.3"][ds]["grace_b16target_online"] = round((src["mIoU"] - b16["mIoU"]) / gap16, 3)
            summ["srccal_rate@0.3"][ds]["cascade"] = src["refine_rate"]
        pts = {r["family"] + "/" + r["run"]: (r["ms"], r["mIoU"]) for r in rows if r["dataset"] == ds
               and not (r["family"] == "cascade" and r["run"].startswith(("cascade_grace_", "b16gate")))}
        front = pareto(pts)
        g16 = [k for k in pts if k.startswith("cascade/cascade_grace16")]
        g224 = [k for k in pts if k.startswith("s224/cascade_grace16")]
        summ["pareto"][ds] = {"front": sorted(front, key=lambda k: pts[k][0]),
                              "grace16_cascade_on_front": f"{sum(k in front for k in g16)}/{len(g16)}",
                              "grace16_cascade_s224_on_front": f"{sum(k in front for k in g224)}/{len(g224)}"}
    for k in ("gated_b8_share@0.3", "cascade_share@0.3"):
        pols = [p for p in next(iter(summ[k].values())) if all(p in summ[k][d] for d in DS)]
        summ[k]["mean"] = {p: round(sum(summ[k][d][p] for d in DS) / len(DS), 3) for p in pols}
    (R / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps({k: summ[k]["mean"] for k in ("gated_b8_share@0.3", "cascade_share@0.3")}, indent=1))
    for ds in DS:
        print(ds, "GRACE cascade points on the Pareto front: stride 112", summ["pareto"][ds]["grace16_cascade_on_front"],
              "stride 224", summ["pareto"][ds]["grace16_cascade_s224_on_front"])

    # ---------------------------------------------------------------- Pareto figure
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for ax, ds in zip(axes.flat, DS):
        none, b8 = get(rows, ds, "gated", "none"), get(rows, ds, "gated", "all")
        for pol, lab, c, mk in (("grace_lodo", "gate B/8: GRACE", "#1f6feb", "o"),
                                ("grandom", "gate B/8: random", "#9ca3af", "o")):
            xy = [(none["ms"], none["mIoU"])] + curve(rows, ds, "gated", pol) + [(b8["ms"], b8["mIoU"])]
            ax.plot(*zip(*xy), mk + "-", ms=3, lw=1, color=c, alpha=0.55, label=lab)
        for pol, lab, c in (("cascade_grace16", "cascade B/16→B/8: GRACE (B/16 target)", "#dc2626"),
                            ("cascade_random", "cascade: random", "#6b7280"),
                            ("cascade_entropy", "cascade: entropy", "#d97706")):
            xy = curve(rows, ds, "cascade", pol)
            if xy:
                b16 = get(rows, ds, "cheap", "all_dino_vitb16")
                xy = [(b16["ms"], b16["mIoU"])] + xy + [(b8["ms"], b8["mIoU"])]
                ax.plot(*zip(*xy), "s-", ms=4, lw=1.6, color=c, label=lab)
        for fam_pol, start, end, lab, c in (
                ("online", none, b8, "gate B/8: GRACE, online threshold", "#1e3a8a"),
                ("cascade_online", get(rows, ds, "cheap", "all_dino_vitb16"), b8,
                 "cascade: GRACE, online threshold", "#f472b6")):
            xy = curve(rows, ds, "srccal", fam_pol)
            if xy:
                xy = [(start["ms"], start["mIoU"])] + xy + [(end["ms"], end["mIoU"])]
                ax.plot(*zip(*xy), "d:", ms=4, lw=1.6, color=c, label=lab)
        s16 = get(rows, ds, "s224", "b16all")
        for pol, lab, c in (("cascade_grace16", "cascade @ stride 224: GRACE", "#7f1d1d"),
                            ("cascade_random", "cascade @ stride 224: random", "#a3a3a3")):
            xy = curve(rows, ds, "s224", pol)
            if xy and s16:
                s8 = get(rows, ds, "cheap", "all_stride224")
                xy = [(s16["ms"], s16["mIoU"])] + xy + ([(s8["ms"], s8["mIoU"])] if s8 else [])
                ax.plot(*zip(*xy), "s--", ms=4, lw=1.6, color=c, label=lab)
        xy = curve(rows, ds, "cascade", "b16gate_grace")
        if xy:
            b16 = get(rows, ds, "cheap", "all_dino_vitb16")
            ax.plot(*zip(*([(none["ms"], none["mIoU"])] + xy + [(b16["ms"], b16["mIoU"])])), "^-", ms=4, lw=1.2,
                    color="#16a34a", label="gate B/16: GRACE")
        for run, lab, mk in (("all_dino_vits16", "uniform S/16", "v"), ("all_dino_vitb16", "uniform B/16", "D"),
                             ("all_dino_vits8", "uniform S/8", "P"), ("all_stride224", "uniform B/8 stride 224", "X"),
                             ("all_stride336", "uniform B/8 stride 336", "*")):
            p = get(rows, ds, "cheap", run)
            if p:
                ax.plot(p["ms"], p["mIoU"], mk, ms=9, color="black", mfc="none", label=lab)
        ax.plot(none["ms"], none["mIoU"], "o", ms=7, color="black", label="cheap head only")
        ax.plot(b8["ms"], b8["mIoU"], "o", ms=7, color="#7c3aed", label="uniform B/8 (ProxyCLIP)")
        ax.set_title(ds)
        ax.set_xlabel("ms / image (V100)")
        ax.set_ylabel("mIoU")
        ax.grid(alpha=0.3)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=9, frameon=False)
    fig.suptitle("Phase 6: accuracy vs cost, label-free estimators (never trained on the target's images or labels)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(FIG / "phase6_pareto.png", dpi=130)

    # ---------------------------------------------------------------- share figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
    for ax, key, pols, title in (
            (axes[0], "gated_b8_share@0.3", [("grace", "#1f6feb"), ("grace_online", "#1e3a8a"),
                                             ("entropy", "#d97706"), ("random", "#9ca3af")],
             "gate B/8 (cheap head → B/8): share of the gain at 30 %"),
            (axes[1], "cascade_share@0.3", [("grace_b16target", "#dc2626"), ("grace_b16target_online", "#f472b6"),
                                            ("grace_b8target", "#93c5fd"),
                                            ("entropy", "#d97706"), ("random", "#9ca3af")],
             "cascade (B/16 → B/8): share of the gain at 30 %")):
        names = DS + ["mean"]
        wdt = 0.8 / len(pols)
        pols = [(p, c) for p, c in pols if p in summ[key]["mean"]]
        wdt = 0.8 / len(pols)
        for i, (p, c) in enumerate(pols):
            ax.bar([j + i * wdt for j in range(len(names))], [summ[key][d][p] for d in names], wdt, color=c, label=p)
        ax.axhline(0.3, color="black", ls=":", lw=1)
        ax.set_xticks([j + 0.4 - wdt / 2 for j in range(len(names))])
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("(mIoU@30% − start) / (end − start)")
    fig.tight_layout()
    fig.savefig(FIG / "phase6_share.png", dpi=130)


if __name__ == "__main__":
    main()
