#!/usr/bin/env python
"""Phase 5: train the deployable GRACE estimators and export them for the gated pipeline. Laptop.

The CCR env has torch but no LightGBM, so the deployed estimator is the MLP regressor (same real
mIoU curve as the GBT on held-out COCO-Stuff, Phase 4). disagree_merged is left out (Phase 4 v2).

  coco: trained on estimator_train (19k COCO-Stuff train images), epoch chosen on estimator_val;
        calibration scores = estimator_val
  ade:  trained on the 1,000 oracle_ade20k images (ADE20K train); 5-fold out-of-fold scores give
        the honest evaluation and the calibration distribution, then one model on all 1,000

Each export (results/phase5/estimators/grace_<name>.pt) holds the MLP weights, the input order
(sorted scalar names, then the 1,024-d embedding), the input normalisation, and calibration
quantiles (0..1000 per mille) of the learned score and of the cheap-pass entropy, so a policy can
turn a budget b (share of windows to refine) into a score threshold.

    python estimator/export.py results/phase4 --out results/phase5/estimators
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load, mlp, mlp_predict, spearman, proxy_curve  # noqa: E402  (imports torch first)
import torch  # noqa: E402

DROP = ("disagree_merged",)
QS = np.linspace(0, 1, 1001)


def report(s, d):
    pc = proxy_curve(s, d["dcorrect"])
    return {"spearman": round(spearman(s, d["dcorrect"]), 4), "share@0.1": pc["0.1"], "share@0.2": pc["0.2"],
            "share@0.3": pc["0.3"], "share@0.5": pc["0.5"]}


def feats(d):
    return np.concatenate([d["X"], d["E"]], 1)


def save(path, mm, names, calib_learned, calib_entropy, meta):
    net = mm["net"]
    torch.save({"state": net.state_dict(),
                "layers": [m.in_features for m in net if hasattr(m, "in_features")] + [1],
                "scalar_names": names, "emb_dim": 1024,
                "mu": torch.tensor(mm["mu"]), "sd": torch.tensor(mm["sd"]),
                "calib": {"learned": torch.tensor(np.quantile(calib_learned, QS), dtype=torch.float32),
                          "entropy": torch.tensor(np.quantile(calib_entropy, QS), dtype=torch.float32)},
                "meta": meta}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = load([R / f"est_train_{i}" for i in range(4)], DROP)
    va = load([R / "est_val"], DROP)
    co, ad = load([R / "oracle_coco"], DROP), load([R / "oracle_ade"], DROP)
    res = {}

    # COCO-Stuff estimator
    mm = mlp("reg", feats(tr), tr["dcorrect"], feats(va), va["dcorrect"])
    sva = mlp_predict(mm, feats(va))
    res["coco"] = {"est_val": report(sva, va), "oracle_coco": report(mlp_predict(mm, feats(co)), co),
                   "oracle_ade (cross-dataset)": report(mlp_predict(mm, feats(ad)), ad)}
    save(out / "grace_coco.pt", mm, tr["names"], sva, va["entropy"],
         {"trained_on": "splits/estimator_train.txt (COCO-Stuff train)", "calibrated_on": "splits/estimator_val.txt"})
    print("coco", res["coco"], flush=True)

    # ADE20K estimator: 5-fold OOF, then all images
    names = np.array([k[0] for k in ad["keys"]])
    fold = np.array([zlib.crc32(n.encode()) % 5 for n in names])
    inner = np.array([zlib.crc32(("v" + n).encode()) % 10 == 0 for n in names])   # epoch-selection images
    Fa, y = feats(ad), ad["dcorrect"]
    oof = np.zeros(len(y))
    for k in range(5):
        t = (fold != k)
        m_k = mlp("reg", Fa[t & ~inner], y[t & ~inner], Fa[t & inner], y[t & inner])
        oof[fold == k] = mlp_predict(m_k, Fa[fold == k])
    res["ade"] = {"oracle_ade (5-fold OOF)": report(oof, ad)}
    mm = mlp("reg", Fa[~inner], y[~inner], Fa[inner], y[inner])
    save(out / "grace_ade.pt", mm, ad["names"], oof, ad["entropy"],
         {"trained_on": "splits/oracle_ade20k.txt (ADE20K train, 1,000 images)",
          "calibrated_on": "5-fold out-of-fold scores on the same images"})
    with open(out / "oof_ade.csv", "w") as f:
        f.write("name,win,mlp_ade\n")
        f.writelines(f"{n},{w},{s:.6g}\n" for (n, w), s in zip(ad["keys"], oof))
    print("ade", res["ade"], flush=True)
    res["reference_ade"] = {"entropy": report(ad["entropy"], ad), "oracle": report(y, ad)}
    (out / "export.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
