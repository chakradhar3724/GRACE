#!/usr/bin/env python
"""Phase 4: why does the estimator not transfer to ADE20K, and what fixes it? Runs on a laptop.

Variants of gbt_reg (huber regression on dcorrect, as train.py), each scored on oracle_coco and
oracle_ade (Spearman with dcorrect, proxy share of the gain at 10/20/30 % budgets):
  COCO-only training, feature sets:  full (scalars + pooled CLIP + text emb), no_text, no_pooled,
                                      scalars, scalars + per-image z-scores
  COCO + ADE, 5-fold by ADE image:    ADE windows of 4 folds added to the COCO training set (weight w),
                                      scored on the 5th fold; out-of-fold scores over all 1,000 images
  ADE only, 5-fold:                   same folds, no COCO

    python estimator/transfer_exp.py results/phase4 --out results/phase4/transfer
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load, spearman, proxy_curve  # noqa: E402

DROP = ("disagree_merged",)


def fit(Xtr, ytr, Xva, yva, wtr=None):
    import lightgbm as lgb
    p = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.7,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=8,
             objective="huber", alpha=float(np.quantile(np.abs(ytr), 0.9)), metric="l2")
    m = lgb.train(p, lgb.Dataset(Xtr, ytr, weight=wtr), 3000, valid_sets=[lgb.Dataset(Xva, yva)],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    return lambda X: m.predict(X, num_iteration=m.best_iteration)


def score(s, d):
    pc = proxy_curve(s, d["dcorrect"])
    return {"rho": round(spearman(s, d["dcorrect"]), 3), **{f"share@{b}": pc[b] for b in ("0.1", "0.2", "0.3")}}


def imgz(d):
    """Scalars z-scored within each image (how a window compares with its siblings)."""
    names = np.array([k[0] for k in d["keys"]])
    Z = np.zeros_like(d["X"])
    for n in np.unique(names):
        i = names == n
        x = d["X"][i]
        Z[i] = (x - x.mean(0)) / (x.std(0) + 1e-6) if i.sum() > 1 else 0
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Path(a.root)
    tr = load([R / f"est_train_{i}" for i in range(4)], DROP)
    va = load([R / "est_val"], DROP)
    co, ad = load([R / "oracle_coco"], DROP), load([R / "oracle_ade"], DROP)
    E = 512
    sets = {
        "full": lambda d: np.concatenate([d["X"], d["E"]], 1),
        "no_text": lambda d: np.concatenate([d["X"], d["E"][:, :E]], 1),
        "no_pooled": lambda d: np.concatenate([d["X"], d["E"][:, E:]], 1),
        "scalars": lambda d: d["X"],
        "scalars+imgz": lambda d: np.concatenate([d["X"], imgz(d)], 1),
    }
    res = {}
    for k, f in sets.items():
        pr = fit(f(tr), tr["dcorrect"], f(va), va["dcorrect"])
        res[f"coco_only/{k}"] = {"oracle_coco": score(pr(f(co)), co), "oracle_ade": score(pr(f(ad)), ad)}
        print(k, res[f"coco_only/{k}"], flush=True)

    # 5-fold by ADE image
    fold = np.array([zlib.crc32(n.encode()) % 5 for n, _ in ad["keys"]])
    for feat in ("full", "scalars+imgz"):
        f = sets[feat]
        Ftr, Fva, Fad = f(tr), f(va), f(ad)
        for w in (1.0, 4.0, None):                     # None = ADE only
            oof = np.zeros(len(fold))
            for k in range(5):
                tk, te = fold != k, fold == k
                if w is None:
                    inner = tk & (np.arange(len(fold)) % 10 == 0)    # small ADE early-stopping set
                    pr = fit(Fad[tk & ~inner], ad["dcorrect"][tk & ~inner], Fad[inner], ad["dcorrect"][inner])
                else:
                    X = np.concatenate([Ftr, Fad[tk]])
                    y = np.concatenate([tr["dcorrect"], ad["dcorrect"][tk]])
                    wt = np.concatenate([np.ones(len(Ftr)), np.full(tk.sum(), w)])
                    pr = fit(X, y, Fva, va["dcorrect"], wt)
                oof[te] = pr(Fad[te])
            name = f"{'ade_only' if w is None else f'coco+ade_w{w:g}'}/{feat}"
            res[name] = {"oracle_ade_5fold": score(oof, ad)}
            print(name, res[name], flush=True)
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / f"oof_{name.replace('/', '_')}.csv", "w") as fh:
                fh.write("name,win,score\n")
                fh.writelines(f"{n},{wn},{s:.6g}\n" for (n, wn), s in zip(ad["keys"], oof))
    res["reference"] = {"entropy": score(ad["entropy"], ad), "oracle": score(ad["dcorrect"], ad),
                        "random": score(np.random.default_rng(0).random(len(fold)), ad)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["reference"]))


if __name__ == "__main__":
    main()
