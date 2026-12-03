#!/usr/bin/env python
"""Phase 3 figures from the oracle-study outputs (runs on a laptop; no GPU, no model).

    python analysis/phase3_plots.py results/phase3/coco_stuff results/phase3/ade20k
Writes analysis/figures/phase3_<dataset>_{curves,gain_hist,entropy_vs_gain}.png
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
STYLE = {"oracle": ("#1a7f37", "-", "oracle (true gain, merged)"),
         "oracle_acc": ("#1a7f37", ":", "oracle (window accuracy gain)"),
         "entropy": ("#cf222e", "-", "entropy"),
         "margin": ("#9a6700", "-", "top-2 margin"),
         "random": ("#5b6470", "--", "random (mean of 3)")}


def load(d):
    d = Path(d)
    curves = json.loads((d / "curves.json").read_text())
    summ = json.loads((d / "summary.json").read_text())
    with open(d / "windows.csv") as f:
        rows = list(csv.DictReader(f))
    return curves, summ, rows


def plot(d):
    curves, s, rows = load(d)
    name = s["dataset"] + ("" if s["vfm"] == "dino" else "_" + s["vfm"])
    FIG.mkdir(exist_ok=True)
    none, full = s["refine_none"]["mIoU"], s["refine_all"]["mIoU"]

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for k, (c, ls, lab) in STYLE.items():
        b = sorted(curves[k], key=float)
        ax.plot([100 * float(x) for x in b], [curves[k][x]["mIoU"] for x in b], ls, color=c, label=lab, lw=1.8, marker="o", ms=3)
    ax.axhline(none + 0.8 * (full - none), color="#0b5cad", lw=0.8, ls=":")
    ax.text(1, none + 0.8 * (full - none) + 0.05, "80 % of the gain", fontsize=7, color="#0b5cad")
    ax.axvline(50, color="#999", lw=0.6)
    ax.set_xlabel("windows refined (% of all windows)")
    ax.set_ylabel("mIoU")
    ax.set_title(f"{name}: budget vs accuracy ({s['images']} train images)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / f"phase3_{name}_curves.png", dpi=160)
    plt.close(fig)

    g = np.array([float(r["dcorrect"]) for r in rows])
    gw = np.array([float(r["g_win"]) for r in rows])
    ent = np.array([float(r["entropy"]) for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].hist(np.clip(gw * 100, -20, 40), bins=60, color="#0b5cad")
    ax[0].axvline(0, color="k", lw=0.6)
    ax[0].set_xlabel("window accuracy gain g(w), points (clipped)")
    ax[0].set_ylabel("windows")
    dist = s["gain_distribution"]["g_win"]
    ax[0].set_title(f"improve {dist['improve']:.0%} · same {dist['same']:.0%} · worse {dist['worse']:.0%}", fontsize=8)
    srt = np.sort(g)[::-1]
    pos = np.cumsum(srt.clip(0)) / max(srt.clip(0).sum(), 1)
    ax[1].plot(100 * np.arange(1, len(g) + 1) / len(g), 100 * pos, color="#1a7f37")
    ax[1].set_xlabel("top windows by true gain (%)")
    ax[1].set_ylabel("share of total positive gain (%)")
    ax[1].grid(alpha=0.25)
    fig.suptitle(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"phase3_{name}_gain_hist.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.scatter(ent, gw * 100, s=3, alpha=0.3, color="#0b5cad")
    ax.axhline(0, color="k", lw=0.6)
    rho = s["correlation_with_g_win"]["entropy"]["spearman"]
    ax.set_xlabel("mean entropy of the cheap prediction")
    ax.set_ylabel("true accuracy gain g(w), points")
    ax.set_title(f"{name}: entropy vs gain, Spearman {rho:+.2f}", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / f"phase3_{name}_entropy_vs_gain.png", dpi=160)
    plt.close(fig)
    print(name, "figures ->", FIG)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        plot(d)
