#!/usr/bin/env python
"""Phase 5b figures: estimator learning curves (more labelled images) and the model search.
Share of the refine-all gain kept at 30 % of windows on the held-out test images (proxy, dcorrect).

    python analysis/phase5b_plots.py
Writes analysis/figures/phase5b_learning_curves.png and phase5b_model_search.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("results/phase5")
FIG = Path(__file__).resolve().parent / "figures"


def main():
    coco = json.loads((R / "coco_curve.json").read_text())
    ade = json.loads((R / "ade_extra.json").read_text())["curve"]
    sc_all = json.loads((R / "search_coco_all.json").read_text())
    sa = json.loads((R / "search_ade.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, title, d, extra in ((axes[0], "COCO-Stuff (test: 1,000 held-out images)", coco,
                                 (sc_all["train_images"], sc_all["mlp"], sc_all["gbt"], sc_all["mlp_wide_ens5"])),
                                (axes[1], "ADE20K (test: 1,000 held-out images)", ade, None)):
        n = sorted(int(k) for k in d)
        ax.plot(n, [d[str(k)]["mlp"]["share@0.3"] for k in n], "o-", color="#93c5fd", label="single MLP")
        ax.plot(n, [d[str(k)]["gbt"]["share@0.3"] for k in n], "s-", color="#d97706", label="GBT")
        if extra:
            N, m, g, e = extra
            ax.plot([n[-1], N], [d[str(n[-1])]["mlp"]["share@0.3"], m["share@0.3"]], "o--", color="#93c5fd")
            ax.plot([n[-1], N], [d[str(n[-1])]["gbt"]["share@0.3"], g["share@0.3"]], "s--", color="#d97706")
            ax.plot([N], [e["share@0.3"]], "*", ms=14, color="#1f6feb", label="final: 5-MLP ensemble")
        else:
            ax.plot([n[-1]], [sa["mlp_ens5"]["share@0.3"]], "*", ms=14, color="#1f6feb", label="final: 5-MLP ensemble")
        ax.axhline(0.30, color="#6b7280", ls=":", label="random (0.30)")
        ax.set_xscale("log")
        ax.set_xlabel("labelled training images (log scale)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of gain kept at 30% of windows")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "phase5b_learning_curves.png", dpi=150)

    models = ["mlp", "mlp_wide", "mlp_deep", "mlp_reg", "mlp_rank", "gbt", "mlp_ens5", "mlp_wide_ens5",
              "blend_gbt_mlpens5"]
    labels = ["MLP", "wide MLP", "deep MLP", "MLP strong reg.", "MLP rank loss", "GBT", "5-MLP ens.",
              "5-wide-MLP ens.", "GBT + ens. blend"]
    sc = json.loads((R / "search_coco_19k.json").read_text())
    fig, ax = plt.subplots(figsize=(11, 3.6))
    w = 0.38
    xs = range(len(models))
    ax.bar([x - w / 2 for x in xs], [sc[m]["share@0.3"] for m in models], w, color="#60a5fa", label="COCO-Stuff (19k imgs)")
    ax.bar([x + w / 2 for x in xs], [sa[m]["share@0.3"] for m in models], w, color="#f59e0b", label="ADE20K (19.2k imgs)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.5, 0.75)
    ax.set_ylabel("share of gain at 30%")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "phase5b_model_search.png", dpi=150)


if __name__ == "__main__":
    main()
