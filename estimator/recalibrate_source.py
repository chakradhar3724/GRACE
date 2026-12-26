#!/usr/bin/env python
"""Phase 6c: non-transductive calibration of the leave-one-domain-out estimators. CCR, CPU.

lodo_export.py sets each member's z-scoring and the global thresholds from the target dataset's own unlabelled val
windows (transductive). Here the same trained members (weights unchanged) are recalibrated on the SOURCE val
windows only: the val gain logs of the benchmarks outside the held-out domain, each capped at --cap windows so they
weigh about equally. The target's images are then used only at test time.

  $OUT/grace_<name>src_<dataset>.pt     policy spec grace:<name>src_<dataset>:<b>   (gentropy:<name>src_... too)
  $OUT/<name>src_<domain>.json          realised refine rate on the target's windows at each budget (no labels)

    python estimator/recalibrate_source.py --domain ade --val $PROJ/results/phase6 --est $PROJ/results/phase6/estimators
    python estimator/recalibrate_source.py --domain ade --val ... --est ... --tag b16      # cascade (lodo16) estimators
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from export import QS  # noqa: E402
from lodo import DOMAINS, DROP, feats  # noqa: E402
from train import load  # noqa: E402
from grace.policies import _mlp  # noqa: E402

BUD = (0.1, 0.2, 0.3, 0.5)


@torch.no_grad()
def member_scores(ck, X):
    Xn = torch.tensor((X - ck["mu"].numpy()) / ck["sd"].numpy(), dtype=torch.float32)
    out = []
    for m in ck["members"]:
        net = _mlp(m["layers"]).eval()
        net.load_state_dict(m["state"])
        out.append(np.concatenate([net(Xn[i:i + 65536]).squeeze(1).numpy() for i in range(0, len(Xn), 65536)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(DOMAINS))
    ap.add_argument("--val", required=True)
    ap.add_argument("--est", required=True)
    ap.add_argument("--cap", type=int, default=40000)
    ap.add_argument("--tag", default="", choices=["", "b16"])
    ap.add_argument("--name", help="estimator family to recalibrate (default lodo, or lodo16 with --tag b16)")
    a = ap.parse_args()
    V, E = Path(a.val), Path(a.est)
    vpre, name = ("b16_val", "lodo16") if a.tag else ("val", "lodo")
    name = a.name or name
    rng = np.random.default_rng(0)

    Xs, ents, used = [], [], []
    for dom, dss in DOMAINS.items():
        if dom == a.domain:
            continue
        for ds in dss:
            d = load(sorted(V.glob(f"{vpre}_{ds}_*")), DROP)
            idx = rng.permutation(len(d["X"]))[:a.cap]
            Xs.append(feats(d, "full")[idx]), ents.append(d["entropy"][idx])
            used.append(f"{ds} val ({len(idx)} windows)")
    Xsrc, Esrc = np.concatenate(Xs), np.concatenate(ents)
    print("calibration sources:", "; ".join(used), flush=True)

    res = {"domain": a.domain, "calibration_sources": used, "targets": {}}
    for ds in DOMAINS[a.domain]:
        ck = torch.load(E / f"grace_{name}_{ds}.pt", map_location="cpu")
        raw = member_scores(ck, Xsrc)
        zs = [(float(s.mean()), float(s.std() + 1e-9)) for s in raw]
        score = sum((s - m) / v for s, (m, v) in zip(raw, zs)) / len(zs)
        q_l, q_e = np.quantile(score, QS), np.quantile(Esrc, QS)
        # realised refine rate on the target's own windows (no labels; the eval runs measure it again)
        d = load(sorted(V.glob(f"{vpre}_{ds}_*")), DROP)
        traw = member_scores(ck, feats(d, "full"))
        tscore = sum((s - m) / v for s, (m, v) in zip(traw, zs)) / len(zs)
        rate = {str(b): {"learned": float((tscore > np.quantile(q_l, 1 - b)).mean()),
                         "entropy": float((d["entropy"] > np.quantile(q_e, 1 - b)).mean())} for b in BUD}
        res["targets"][ds] = {"windows": len(tscore), "realised_rate": rate}
        print(ds, json.dumps(rate), flush=True)
        ck = dict(ck, members=[dict(m, z=z) for m, z in zip(ck["members"], zs)],
                  calib={"learned": torch.tensor(q_l, dtype=torch.float32),
                         "entropy": torch.tensor(q_e, dtype=torch.float32)},
                  meta=dict(ck["meta"], calibrated_on="source val windows only (non-transductive): " + "; ".join(used)))
        torch.save(ck, E / f"grace_{name}src_{ds}.pt")
    (E / f"{name}src_{a.domain}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
