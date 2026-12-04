#!/usr/bin/env python
"""Phase 5b: export the final estimators (MLP seed ensembles, all logged training data). Laptop.

  coco: train est_train_* + coco_extra_*, epochs chosen on est_val, calibrated on est_val,
        test oracle_coco (held out)
  ade:  train ade_extra*_* (19,210 images) minus a 10% image-level split for epoch selection,
        calibrated on oracle_ade (held out, also the test set; calibration only sets thresholds)
Output results/phase5/estimators/grace_<name>.pt in the v2 format read by grace/policies.py:
  members [{state, layers, z=(mean, std) of the member's calibration scores}], scalar_names,
  emb_dim, mu, sd, calib {learned, entropy} (1001 quantiles), meta. Score = mean of z-scored members.

    python estimator/export_v2.py results/phase4 coco --name coco2 --hidden 512 128 --dropout 0.3 --seeds 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import QS, feats, report  # noqa: E402
from model_search import fit_mlp, pred, splits  # noqa: E402
from train import load  # noqa: E402
from export import DROP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("ds", choices=["coco", "ade"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 128])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results/phase5/estimators")
    a = ap.parse_args()
    R, out = Path(a.root), Path(a.out)
    (Xtr, ytr), (Xva, yva), te, n_img = splits(R, a.ds)
    Xte = feats(te)
    if a.ds == "coco":
        cal = load([R / "est_val"], DROP)
        Xcal, ecal, cal_name = Xva, cal["entropy"], "splits/estimator_val.txt"
    else:
        Xcal, ecal, cal_name = Xte, te["entropy"], "splits/oracle_ade20k.txt (held out)"
    names = load([R / ("est_val" if a.ds == "coco" else "oracle_ade")], DROP)["names"]
    members, s_cal, s_te = [], 0, 0
    for seed in range(a.seeds):
        m = fit_mlp(Xtr, ytr, Xva, yva, hidden=tuple(a.hidden), dropout=a.dropout, seed=seed)
        c = pred(m, Xcal)
        z = (float(c.mean()), float(c.std() + 1e-9))
        members.append({"state": m["net"].state_dict(), "layers": [Xtr.shape[1], *a.hidden, 1], "z": z})
        s_cal = s_cal + (c - z[0]) / z[1]
        s_te = s_te + (pred(m, Xte) - z[0]) / z[1]
        print(f"seed {seed}: test {report(pred(m, Xte), te)}", flush=True)
        mu, sd = m["mu"], m["sd"]                      # identical for every seed (same training data)
    s_cal, s_te = s_cal / a.seeds, s_te / a.seeds
    rep = {"train_images": n_img, "train_windows": int(len(ytr)), "hidden": a.hidden, "seeds": a.seeds,
           "test": report(s_te, te)}
    print("ensemble", rep, flush=True)
    torch.save({"members": members, "scalar_names": names, "emb_dim": 1024,
                "mu": torch.tensor(mu), "sd": torch.tensor(sd),
                "calib": {"learned": torch.tensor(np.quantile(s_cal, QS), dtype=torch.float32),
                          "entropy": torch.tensor(np.quantile(ecal, QS), dtype=torch.float32)},
                "meta": {"dataset": a.ds, "train_images": n_img, "calibrated_on": cal_name, **rep}},
               out / f"grace_{a.name}.pt")
    (out / f"export_{a.name}.json").write_text(json.dumps(rep, indent=1) + "\n")
    with open(out / f"scores_{a.name}_test.csv", "w") as f:
        f.write(f"name,win,{a.name}\n")
        f.writelines(f"{k},{w},{v:.6g}\n" for (k, w), v in zip(te["keys"], s_te))


if __name__ == "__main__":
    main()
