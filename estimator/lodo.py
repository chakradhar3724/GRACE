#!/usr/bin/env python
"""Phase 6: does the estimator work on a dataset it never saw, without that dataset's labels? Laptop.

Leave-one-domain-out over the 8 benchmarks' val gain logs (results/phase6/val_<dataset>_*, gain_logging --val).
Datasets that share images are one domain and are held out together:
    voc (voc21, voc20) | context (context60, context59) | coco (coco_stuff, coco_object) | ade (ade20k) | city
For every held-out domain the estimator is trained on the other four (each dataset weighted equally, target
dcorrect divided by that dataset's std so no dataset dominates) and scored on the held-out datasets:
Spearman with dcorrect and the proxy share of gain kept at 10 / 20 / 30 / 50 % of windows.

Variants (all label-free on the target):
  full        scalars + pooled CLIP + text embedding, one standardisation from the training sources
  scalars     the 33 scalar features only
  no_text     scalars + pooled CLIP (drops the vocabulary-specific text embedding)
  dsnorm      full, but every dataset's features (target included) z-scored with its own mean / std;
              the target's statistics come from its unlabelled windows (AdaBN-style)
  dsnorm_sc   dsnorm on scalars only
References: random (expected share = budget), entropy, oracle (= 1.0 at the budget cap), and
  in_domain   5-fold by image on the target's own labels (what per-dataset training reaches here)

    python estimator/lodo.py results/phase6 --out results/phase6/lodo.json [--model gbt|mlp] [--domains ade]
On CCR: sbatch --array=0-4 slurm/phase6_lodo.sbatch   (one held-out domain per task, MLP)
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load, spearman, gbt, gbt_predict  # noqa: E402

DROP = ("disagree_merged",)
DOMAINS = {"voc": ["voc21", "voc20"], "context": ["context60", "context59"], "coco": ["coco_stuff", "coco_object"],
           "ade": ["ade20k"], "city": ["cityscapes"]}
BUD = (0.1, 0.2, 0.3, 0.5)
VARIANTS = ("full", "scalars", "no_text", "dsnorm", "dsnorm_sc")


def share(score, gain):
    order = np.argsort(-score, kind="stable")
    tot = gain.sum()
    return {str(b): round(float(gain[order[:int(round(b * len(gain)))]].sum() / tot), 4) for b in BUD}


def report(score, d):
    return {"spearman": round(spearman(score, d["dcorrect"]), 4), **{f"share@{k}": v
                                                                       for k, v in share(score, d["dcorrect"]).items()}}


def feats(d, variant):
    E = d["E"]
    if variant in ("scalars", "dsnorm_sc"):
        return d["X"]
    if variant == "no_text":
        return np.concatenate([d["X"], E[:, :E.shape[1] // 2]], 1)
    return np.concatenate([d["X"], E], 1)


def zself(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-6)


def img_fold(d, k, n=5):
    return np.array([zlib.crc32(r[0].encode()) % n == k for r in d["keys"]])


def fit(model, Xtr, ytr, seed=0):
    """Train with a random 10% val split for early stopping; returns a predict function."""
    rng = np.random.default_rng(seed)
    va = rng.random(len(ytr)) < 0.1
    if model == "gbt":
        m = gbt("reg", Xtr[~va], ytr[~va], Xtr[va], ytr[va], seed=seed)
        return lambda X: gbt_predict(m, X)
    from model_search import fit_mlp, pred
    m = fit_mlp(Xtr[~va], ytr[~va], Xtr[va], ytr[va], hidden=(256, 64), dropout=0.3, seed=seed)
    return lambda X: pred(m, X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gbt", choices=["gbt", "mlp"])
    ap.add_argument("--cap", type=int, default=40000, help="max training windows per source dataset")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--domains", default=",".join(DOMAINS), help="held-out domains to run (one per array task)")
    args = ap.parse_args()
    import os
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))
    R = Path(args.root)
    D = {}
    for ds in sum(DOMAINS.values(), []):
        dirs = sorted(R.glob(f"val_{ds}_*"))
        if dirs:
            D[ds] = load(dirs, drop=DROP)
            print(f"{ds}: {len(D[ds]['X'])} windows, {len({k[0] for k in D[ds]['keys']})} images", flush=True)
    rng = np.random.default_rng(0)
    res = {}
    for dom, held in DOMAINS.items():
        if dom not in args.domains.split(","):
            continue
        held = [h for h in held if h in D]
        src = [s for s in D if s not in DOMAINS[dom]]
        if not held or not src:
            continue
        for ds in held:
            d = D[ds]
            r = res.setdefault(ds, {})
            r["windows"] = len(d["X"])
            r["oracle"] = report(d["dcorrect"], d)
            r["random"] = {"spearman": 0.0, **{f"share@{b}": b for b in BUD}}
            r["entropy"] = report(d["entropy"], d)
            # in-domain reference: 5-fold by image on the target's own labels
            sc = np.zeros(len(d["X"]))
            X = feats(d, "full")
            for k in range(5):
                te = img_fold(d, k)
                sc[te] = fit(args.model, X[~te], d["dcorrect"][~te] / d["dcorrect"].std(), seed=k)(X[te])
            r["in_domain"] = report(sc, d)
            print(ds, "oracle/entropy/in_domain", r["entropy"]["share@0.3"], r["in_domain"]["share@0.3"], flush=True)
        for v in args.variants.split(","):
            Xs, ys = [], []
            for s in src:
                X = feats(D[s], v)
                X = zself(X) if v.startswith("dsnorm") else X
                idx = rng.permutation(len(X))[:args.cap]
                Xs.append(X[idx])
                ys.append(D[s]["dcorrect"][idx] / D[s]["dcorrect"].std())
            f = fit(args.model, np.concatenate(Xs), np.concatenate(ys))
            for ds in held:
                Xte = feats(D[ds], v)
                Xte = zself(Xte) if v.startswith("dsnorm") else Xte
                res[ds][v] = report(f(Xte), D[ds])
                print(f"held out {dom}: {ds} {v} {res[ds][v]}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"model": args.model, "cap": args.cap, "results": res}, indent=1))


if __name__ == "__main__":
    main()
