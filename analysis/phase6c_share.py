#!/usr/bin/env python
"""Phase 6c: non-transductive calibration. Share of the refinement gain at an equal realised refine rate of 30 %.

Policies realise different rates at the same nominal budget (per-image top-k rounds up; global thresholds drift), so
each policy's (realised rate, gain share) points, with (0, 0) and (1, 1), are linearly interpolated at rate 0.3.
gate = cheap head -> B/8 on selected windows; cascade = B/16 everywhere -> B/8 on selected windows.
Writes results/phase6/share_at_rate0.3.json and analysis/figures/phase6c_share.png.

    python analysis/phase6c_share.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import json

import numpy as np
def g(ds,fam,r):
    f=f"results/phase6/runs/{fam}/{ds}/{r}/metrics.json"
    try: d=json.load(open(f))
    except FileNotFoundError: return None
    return d["metrics"]["mIoU"],d["refine_rate"]
DS=["voc21","voc20","context60","context59","coco_stuff","coco_object","ade20k","cityscapes"]
B=["0.1","0.2","0.3","0.5"]
setups={"gate":{"start":("gated","none"),"end":("gated","all"),
         "pols":{"GRACE transductive":("gated","grace_lodo_"),"GRACE online":("srccal","online_"),"GRACE per-image":("srccal","topk_"),
                 "entropy global (transd.)":("gated","gentropy_"),"entropy per-image":("srccal","ptentropy_"),"random":("gated","grandom_")}},
        "cascade":{"start":("cheap","all_dino_vitb16"),"end":("gated","all"),
         "pols":{"GRACE transductive":("cascade","cascade_grace16_"),"GRACE online":("srccal","cascade_online_"),"GRACE per-image":("srccal","cascade_topk_"),
                 "entropy global (transd.)":("cascade","cascade_entropy_"),"entropy per-image":("srccal","cascade_ptentropy_"),"random":("cascade","cascade_random_")}}}
out={}
for name,s in setups.items():
    out[name]={}
    for pol,(fam,pre) in s["pols"].items():
        vals=[]
        for ds in DS:
            a=g(ds,*s["start"]) or g(ds,"cascade","b16all"); b=g(ds,*s["end"])
            pts=[(0.0,0.0)]+[((x[1]),(x[0]-a[0])/(b[0]-a[0])) for x in (g(ds,fam,pre+k) for k in B) if x]+[(1.0,1.0)]
            pts.sort(); r,sh=zip(*pts)
            vals.append(float(np.interp(0.3,r,sh)))
        out[name][pol]={"per_dataset":dict(zip(DS,[round(v,3) for v in vals])),"mean":round(float(np.mean(vals)),3)}
        print(f"{name:8s} {pol:26s}"," ".join(f"{v:.2f}" for v in vals),f"| mean {np.mean(vals):.3f}")
json.dump(out,open("results/phase6/share_at_rate0.3.json","w"),indent=1)

FIG = Path(__file__).resolve().parent / "figures"
COL = {"GRACE transductive": "#93c5fd", "GRACE online": "#1f6feb", "GRACE per-image": "#16a34a",
       "entropy global (transd.)": "#fcd34d", "entropy per-image": "#d97706", "random": "#9ca3af"}
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), sharey=True)
names = DS + ["mean"]
for ax, (setup, title) in zip(axes, (("gate", "gate B/8 (cheap head -> B/8)"), ("cascade", "cascade (B/16 -> B/8)"))):
    pols = list(out[setup])
    wdt = 0.8 / len(pols)
    for i, p in enumerate(pols):
        v = [out[setup][p]["per_dataset"][d] for d in DS] + [out[setup][p]["mean"]]
        ax.bar([j + i * wdt for j in range(len(names))], v, wdt, color=COL[p], label=p)
    ax.axhline(0.3, color="black", ls=":", lw=1)
    ax.set_xticks([j + 0.4 - wdt / 2 for j in range(len(names))])
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_title(title + ": share of the gain at a realised refine rate of 30 %", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("(mIoU - start) / (end - start)")
axes[1].legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "phase6c_share.png", dpi=130)
