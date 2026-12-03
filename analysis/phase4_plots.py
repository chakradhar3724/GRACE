#!/usr/bin/env python
"""Phase 4 figures: real mIoU budget curves of the learned estimators vs entropy, ConfidNet-style,
random and the oracle (from gain_logging/run.py --scores runs). Runs on a laptop.

    python analysis/phase4_plots.py results/phase4/curves_val results/phase4/curves_oracle_coco results/phase4/curves_oracle_ade
Writes analysis/figures/phase4_<name>_curves.png and prints a table of retained gain.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
STYLE = {"oracle": ("#1a7f37", "-", "oracle (true gain)"),
         "gbt_reg_emb": ("#0b5cad", "-", "GRACE estimator (GBT + embeddings)"),
         "mlp_reg": ("#6f42c1", "-", "GRACE estimator (MLP)"),
         "gbt_reg": ("#0b5cad", ":", "GBT, scalar features only"),
         "entropy": ("#cf222e", "-", "entropy"),
         "confidnet": ("#9a6700", "--", "ConfidNet-style (predicted error)"),
         "random": ("#5b6470", "--", "random (mean of 3)")}


def plot(d):
    d = Path(d)
    c = json.loads((d / "curves.json").read_text())
    s = json.loads((d / "summary.json").read_text())
    name = d.name.replace("curves_", "")
    none, full = s["refine_none"]["mIoU"], s["refine_all"]["mIoU"]
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    for k, (col, ls, lab) in STYLE.items():
        if k not in c:
            continue
        b = sorted(c[k], key=float)
        ax.plot([100 * float(x) for x in b], [c[k][x]["mIoU"] for x in b], ls, color=col, label=lab, lw=1.8, marker="o", ms=2.5)
    ax.axhline(none + 0.8 * (full - none), color="#999", lw=0.7, ls=":")
    ax.text(1, none + 0.8 * (full - none) + 0.04, "80 % of the gain", fontsize=7, color="#777")
    ax.set_xlabel("windows refined (% of all windows)")
    ax.set_ylabel("mIoU")
    ax.set_title(f"{name}: {s['images']} held-out train images, {s['windows']} windows", fontsize=9)
    ax.legend(fontsize=6.8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"phase4_{name}_curves.png", dpi=160)
    plt.close(fig)

    gap = full - none
    print(f"\n{name}: none {none:.2f}  all {full:.2f}  (share of refine-all gain kept / mIoU)")
    print(f"{'selector':14s}" + "".join(f"{b:>15s}" for b in ("0.1", "0.2", "0.3", "0.5")))
    for k in STYLE:
        if k in c:
            print(f"{k:14s}" + "".join(f"{(c[k][b]['mIoU'] - none) / gap:>8.2f} {c[k][b]['mIoU']:6.2f}" for b in ("0.1", "0.2", "0.3", "0.5")))
    sp = s.get("extra_selectors_spearman_with_dcorrect", {})
    if sp:
        print("spearman with dcorrect:", {k: v["spearman"] for k, v in sp.items()})


if __name__ == "__main__":
    for d in sys.argv[1:]:
        plot(d)
