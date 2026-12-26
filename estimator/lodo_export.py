#!/usr/bin/env python
"""Phase 6: label-free estimators for unseen datasets (leave-one-domain-out), exported for the real pipeline. CCR.

For held-out domain D (voc | context | coco | ade | city) the estimator never sees D's images or labels:
  sources  = val gain logs of the 8 benchmarks outside D (results/phase6/val_*)
             + the large train logs (results/phase4) of COCO-Stuff (est_train, coco_extra, est_val, oracle_coco)
               unless D = coco, and of ADE20K (ade_extra*, oracle_ade) unless D = ade
  each source capped at --cap windows and its dcorrect divided by its own std (sources weigh about equally)
  model    = --seeds MLPs (random 10% early-stopping split), score = mean of z-scored members
Calibration without labels: each member's z and the global thresholds (1001 quantiles) come from the
target dataset's own unlabelled val windows (transductive; no labels used). One file per target dataset:
  $OUT/grace_lodo_<dataset>.pt   (v2 format, grace/policies.py)  ->  policy spec grace:lodo_<dataset>:<b>
Also reports, on the target's labels (evaluation only): ensemble vs one member, and the plain setup of
estimator/lodo.py (val sources only, one MLP) for comparison.

    python estimator/lodo_export.py --domain ade --val $PROJ/results/phase6 --train $PROJ/results/phase4 \
        --out $PROJ/results/phase6/estimators
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import QS  # noqa: E402
from lodo import DOMAINS, DROP, feats, report  # noqa: E402
from model_search import fit_mlp, pred  # noqa: E402
from train import load  # noqa: E402

TRAIN = {"coco": ["est_train_*", "coco_extra_*", "est_val", "oracle_coco"], "ade": ["ade_extra*_*", "oracle_ade"]}
# --tag b16 (cascade, B/8 over B/16 gains from slurm/phase6_b16_log.sbatch): val and train logs both live in --val
TRAIN_TAG = {"b16": {"coco": ["b16_train_coco_stuff_*"], "ade": ["b16_train_ade20k_*"]}}


def sample(d, cap, rng, y=None):
    X = feats(d, "full")
    y = d["dcorrect"] if y is None else y
    idx = rng.permutation(len(X))[:cap]
    return X[idx], y[idx] / y.std()


def fit_split(X, y, seed, **kw):
    va = np.random.default_rng(seed).random(len(y)) < 0.1
    return fit_mlp(X[~va], y[~va], X[va], y[va], seed=seed, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(DOMAINS))
    ap.add_argument("--val", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=40000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 128])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--tag", default="", choices=["", "b16"],
                    help="b16: cascade gains (B/8 over B/16); reads b16_val_* / b16_train_*, writes grace_lodo16_*")
    ap.add_argument("--class-logs", help="class-balanced target (estimator/class_target.py) from the class_deltas.npz logs "
                    "in this folder; train logs without one are skipped; writes grace_lodocb_*")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))
    V, T, out = Path(a.val), Path(a.train), Path(a.out)
    vpre, train, name = "val", TRAIN, "lodo"
    if a.tag:
        vpre, train, name, T = f"{a.tag}_val", TRAIN_TAG[a.tag], "lodo16", V
    target = lambda d, dirs: None
    if a.class_logs:
        from class_target import aligned, class_logs
        assert not a.tag, "class logs exist for the gate only"
        name, cl = "lodocb", Path(a.class_logs)
        target = lambda d, dirs: aligned(d, class_logs([cl / p.name for p in dirs]))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    held = {ds: load(sorted(V.glob(f"{vpre}_{ds}_*")), DROP) for ds in DOMAINS[a.domain]}
    Xs, ys, Xv, yv, used = [], [], [], [], []
    for dom, dss in DOMAINS.items():
        if dom == a.domain:
            continue
        for ds in dss:
            dirs = sorted(V.glob(f"{vpre}_{ds}_*"))
            d = load(dirs, DROP)
            x, y = sample(d, a.cap, rng, target(d, dirs))
            Xs.append(x), ys.append(y), Xv.append(x), yv.append(y)
            used.append(f"{ds} val ({len(y)} windows)")
    for dom, pats in train.items():
        if dom == a.domain:
            continue
        dirs = sorted(p for pat in pats for p in T.glob(pat))
        if a.class_logs:
            dirs = [p for p in dirs if (cl / p.name / "class_deltas.npz").exists()]
        d = load(dirs, DROP)
        x, y = sample(d, a.cap, rng, target(d, dirs))
        Xs.append(x), ys.append(y)
        used.append(f"{dom} train logs ({len(y)} of {len(d['X'])} windows)")
        del d
    X, y = np.concatenate(Xs), np.concatenate(ys)
    print("sources:", "; ".join(used), flush=True)
    names = next(iter(held.values()))["names"]

    res = {"domain": a.domain, "sources": used, "hidden": a.hidden, "seeds": a.seeds, "targets": {}}
    # plain setup of lodo.py on the same split (val sources only, one MLP 256-64), for comparison
    plain = fit_split(np.concatenate(Xv), np.concatenate(yv), 0, hidden=(256, 64), dropout=0.3)
    members, raw = [], {ds: [] for ds in held}
    for seed in range(a.seeds):
        m = fit_split(X, y, seed, hidden=tuple(a.hidden), dropout=a.dropout)
        members.append(m)
        for ds, d in held.items():
            raw[ds].append(pred(m, feats(d, "full")))
        print(f"seed {seed} done", flush=True)
    mu, sd = members[0]["mu"], members[0]["sd"]
    for ds, d in held.items():
        zs = [(float(s.mean()), float(s.std() + 1e-9)) for s in raw[ds]]
        score = sum((s - m) / v for s, (m, v) in zip(raw[ds], zs)) / len(zs)
        res["targets"][ds] = {"windows": len(score), "ensemble": report(score, d),
                              "one_member": report(raw[ds][0], d),
                              "plain_val_only": report(pred(plain, feats(d, "full")), d),
                              "entropy": report(d["entropy"], d)}
        print(ds, json.dumps(res["targets"][ds]), flush=True)
        torch.save({"members": [{"state": m["net"].state_dict(), "layers": [X.shape[1], *a.hidden, 1], "z": z}
                                for m, z in zip(members, zs)],
                    "scalar_names": names, "emb_dim": 1024, "mu": torch.tensor(mu), "sd": torch.tensor(sd),
                    "calib": {"learned": torch.tensor(np.quantile(score, QS), dtype=torch.float32),
                              "entropy": torch.tensor(np.quantile(d["entropy"], QS), dtype=torch.float32)},
                    "meta": {"dataset": ds, "held_out_domain": a.domain, "sources": used,
                             "calibrated_on": f"unlabelled val windows of {ds} (transductive, no labels)"}},
                   out / f"grace_{name}_{ds}.pt")
        with open(out / f"scores_{name}_{ds}.csv", "w") as f:
            f.write(f"name,win,{name}_{ds}\n")
            f.writelines(f"{k},{w},{v:.6g}\n" for (k, w), v in zip(d["keys"], score))
    (out / f"{name}_{a.domain}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
