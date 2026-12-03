#!/usr/bin/env python
"""Phase 4: train benefit estimators on the per-window table and score held-out windows.

Runs on a laptop CPU (LightGBM + PyTorch). Input: the folders written by
    gain_logging/run.py --features [--stream]
each holding windows.csv (targets + scalar features f_*) and emb.npy (pooled CLIP feature and
area-weighted text embedding, same row order).

    python estimator/train.py --train results/phase4/est_train_{0,1,2,3} --val results/phase4/est_val \\
        --test results/phase4/oracle_coco results/phase4/oracle_ade --out results/phase4/models

Models (all predict "refine this window first" scores; higher = refine first):
  gbt_reg      LightGBM regression on the true gain dcorrect
  gbt_rank     LightGBM lambdarank on gain deciles (random groups of 64 windows)
  gbt_bin      LightGBM binary: does refining improve the window (dcorrect > 0)?
  gbt_*_emb    the same with the 1,024 embedding dims added to the 34 scalars
  mlp_reg / mlp_bin / mlp_rank   small MLP (scalars + embeddings), Huber / BCE / RankNet loss
  confidnet    LightGBM regression of the cheap pass's ERROR (1 - acc_base), ConfidNet-style:
               it predicts where the cheap pass is wrong, not where refinement helps
Model selection on --val with a proxy that needs no GPU: share of the total true gain
(sum of dcorrect over all windows) collected by the top-b windows, b = 10 ... 50 %.
The real mIoU curves come from gain_logging/run.py --scores <out>/scores_<set>.csv.
Writes <out>/{results.json, importance.json, scores_<set>.csv, <model>.txt|.pt}
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

try:
    # load PyTorch's OpenMP before LightGBM's: in the other order the two runtimes deadlock on macOS
    import torch  # noqa: F401
    torch.set_num_threads(4)
except ImportError:
    torch = None

BUDGETS = (0.1, 0.2, 0.3, 0.4, 0.5)


def load(dirs, drop=()):
    rows, embs = [], []
    for d in dirs:
        d = Path(d)
        with open(d / "windows.csv") as f:
            rows += list(csv.DictReader(f))
        embs.append(np.load(d / "emb.npy").astype(np.float32))
    names = sorted(k[2:] for k in rows[0] if k.startswith("f_") and k[2:] not in drop)
    X = np.array([[float(r["f_" + k]) for k in names] for r in rows], dtype=np.float32)
    col = lambda k: np.array([float(r[k]) for r in rows])
    E = np.concatenate(embs)
    assert len(E) == len(X), (len(E), len(X))
    return {"rows": rows, "names": names, "X": X, "E": E, "dcorrect": col("dcorrect"), "g_win": col("g_win"),
            "acc_base": col("acc_base"), "entropy": col("f_entropy"), "margin": col("f_margin"),
            "keys": [(r["name"], int(r["win"])) for r in rows]}


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def proxy_curve(score, gain):
    """Share of the total gain (sum over all windows, as refine-all) collected by the top-b windows."""
    order = np.argsort(-score, kind="stable")
    tot = gain.sum()
    out = {}
    for b in BUDGETS:
        k = int(round(b * len(gain)))
        out[str(b)] = round(float(gain[order[:k]].sum() / tot), 4)
    return out


def evaluate(score, d):
    return {"spearman_dcorrect": round(spearman(score, d["dcorrect"]), 4),
            "spearman_g_win": round(spearman(score, d["g_win"]), 4),
            "auc_improves": round(auc(score, d["dcorrect"] > 0), 4),
            "proxy_gain_share": proxy_curve(score, d["dcorrect"])}


def auc(score, y):
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


# ---------------------------------------------------------------------------- LightGBM
def gbt(kind, Xtr, ytr, Xva, yva, seed=0):
    import lightgbm as lgb
    common = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed,
                  num_threads=8)
    if kind == "reg":
        params = {**common, "objective": "huber", "alpha": float(np.quantile(np.abs(ytr), 0.9)), "metric": "l2"}
        dtr, dva = lgb.Dataset(Xtr, ytr), lgb.Dataset(Xva, yva)
    elif kind == "bin":
        params = {**common, "objective": "binary", "metric": "auc"}
        dtr, dva = lgb.Dataset(Xtr, (ytr > 0).astype(int)), lgb.Dataset(Xva, (yva > 0).astype(int))
    elif kind == "rank":
        params = {**common, "objective": "lambdarank", "metric": "ndcg", "eval_at": [16],
                  "lambdarank_truncation_level": 64}
        dtr, dva = (_rank_ds(Xtr, ytr, seed), _rank_ds(Xva, yva, seed + 1))
    else:
        raise ValueError(kind)
    m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    return m


def _rank_ds(X, y, seed, group=64):
    import lightgbm as lgb
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    cuts = np.quantile(y, np.linspace(0, 1, 11)[1:-1])
    lab = np.digitize(y, cuts)                        # deciles 0..9 of the true gain
    sizes = [group] * (len(y) // group) + ([len(y) % group] if len(y) % group else [])
    ds = lgb.Dataset(X[perm], lab[perm], group=sizes)
    ds.perm = perm
    return ds


def gbt_predict(m, X):
    return m.predict(X, num_iteration=m.best_iteration)


# ---------------------------------------------------------------------------- MLP
def mlp(kind, Xtr, ytr, Xva, yva, seed=0, epochs=60):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    tr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    va = torch.tensor((Xva - mu) / sd, dtype=torch.float32)
    scale = float(np.quantile(np.abs(ytr), 0.9)) or 1.0
    yt = torch.tensor(ytr / scale, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(tr.shape[1], 256), nn.GELU(), nn.Dropout(0.2),
                        nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = -1e9, None
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), generator=g)
        for s in range(0, len(tr), 512):
            idx = perm[s:s + 512]
            out = net(tr[idx]).squeeze(1)
            y = yt[idx]
            if kind == "reg":
                loss = nn.functional.huber_loss(out, y, delta=1.0)
            elif kind == "bin":
                loss = nn.functional.binary_cross_entropy_with_logits(out, (y > 0).float())
            elif kind == "rank":                         # RankNet on all pairs inside the batch
                diff = out[:, None] - out[None, :]
                lab = (y[:, None] > y[None, :]).float()
                keep = y[:, None] != y[None, :]
                loss = nn.functional.binary_cross_entropy_with_logits(diff[keep], lab[keep])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pv = net(va).squeeze(1).numpy()
        v = proxy_auc(pv, yva)
        if v > best:
            best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return {"net": net, "mu": mu, "sd": sd}


def mlp_predict(m, X):
    import torch
    with torch.no_grad():
        return m["net"](torch.tensor((X - m["mu"]) / m["sd"], dtype=torch.float32)).squeeze(1).numpy()


def proxy_auc(score, gain):
    """Mean proxy gain share over budgets 10-50 % (the model-selection number)."""
    return float(np.mean(list(proxy_curve(score, gain).values())))


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-mlp", action="store_true")
    ap.add_argument("--drop", nargs="*", default=[], help="scalar features to leave out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr, va = load(args.train, args.drop), load(args.val, args.drop)
    tests = {Path(d).name: load([d], args.drop) for d in args.test}
    assert tr["names"] == va["names"]
    print(f"train {len(tr['X'])} windows, val {len(va['X'])}, features {len(tr['names'])} + emb {tr['E'].shape[1]}", flush=True)
    sets = {"val": va, **tests}
    feats = lambda d, emb: np.concatenate([d["X"], d["E"]], 1) if emb else d["X"]

    models, preds = {}, {k: {} for k in sets}
    for emb in (False, True):
        for kind in ("reg", "rank", "bin"):
            name = f"gbt_{kind}" + ("_emb" if emb else "")
            t = time.time()
            m = gbt(kind, feats(tr, emb), tr["dcorrect"], feats(va, emb), va["dcorrect"])
            models[name] = m
            m.save_model(str(out / f"{name}.txt"), num_iteration=m.best_iteration)
            for s, d in sets.items():
                preds[s][name] = gbt_predict(m, feats(d, emb))
            print(f"{name}: {m.best_iteration} trees, {time.time() - t:.0f}s, val proxy {proxy_auc(preds['val'][name], va['dcorrect']):.4f}", flush=True)
    # ConfidNet-style: predict the cheap pass's error, refine where it is most wrong
    m = gbt("reg", feats(tr, True), 1 - tr["acc_base"], feats(va, True), 1 - va["acc_base"])
    m.save_model(str(out / "confidnet.txt"), num_iteration=m.best_iteration)
    for s, d in sets.items():
        preds[s]["confidnet"] = gbt_predict(m, feats(d, True))
    if not args.skip_mlp:
        import torch
        for kind in ("reg", "bin", "rank"):
            name = f"mlp_{kind}"
            t = time.time()
            mm = mlp(kind, feats(tr, True), tr["dcorrect"], feats(va, True), va["dcorrect"])
            torch.save({"state": mm["net"].state_dict(), "mu": mm["mu"], "sd": mm["sd"]}, out / f"{name}.pt")
            for s, d in sets.items():
                preds[s][name] = mlp_predict(mm, feats(d, True))
            print(f"{name}: {time.time() - t:.0f}s, val proxy {proxy_auc(preds['val'][name], va['dcorrect']):.4f}", flush=True)

    # reference selectors
    for s, d in sets.items():
        preds[s]["entropy"] = d["entropy"]
        preds[s]["low_margin"] = -d["margin"]
        preds[s]["oracle"] = d["dcorrect"]
        preds[s]["random"] = np.random.default_rng(0).random(len(d["dcorrect"]))

    results = {s: {k: evaluate(v, sets[s]) for k, v in p.items()} for s, p in preds.items()}
    learned = [k for k in preds["val"] if k.startswith(("gbt", "mlp"))]
    best = max(learned, key=lambda k: proxy_auc(preds["val"][k], va["dcorrect"]))
    results["best_on_val"] = best
    results["seconds"] = round(time.time() - t0)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")

    # feature importance (gain) of the scalar-only and embedding models
    imp = {}
    for name in ("gbt_reg", "gbt_rank", "gbt_bin"):
        g = models[name].feature_importance("gain")
        imp[name] = dict(sorted(zip(tr["names"], (g / g.sum()).round(4).tolist()), key=lambda x: -x[1]))
    for name in ("gbt_reg_emb", "gbt_rank_emb", "gbt_bin_emb"):
        g = models[name].feature_importance("gain")
        n = len(tr["names"])
        imp[name] = {"scalars": round(float(g[:n].sum() / g.sum()), 4),
                     "pooled_clip": round(float(g[n:n + 512].sum() / g.sum()), 4),
                     "text_emb": round(float(g[n + 512:].sum() / g.sum()), 4)}
    (out / "importance.json").write_text(json.dumps(imp, indent=1) + "\n")

    # score files for gain_logging/run.py --scores (learned models + confidnet)
    keep = learned + ["confidnet"]
    for s, d in sets.items():
        with open(out / f"scores_{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "win", *keep])
            for i, (nm, win) in enumerate(d["keys"]):
                w.writerow([nm, win, *[f"{preds[s][k][i]:.6g}" for k in keep]])

    print(f"\nbest on val (proxy): {best}")
    hdr = f"{'selector':16s}" + "".join(f"{s:>28s}" for s in sets)
    print(hdr + "\n" + " " * 16 + "".join(f"{'rho / share@30%':>28s}" for _ in sets))
    for k in preds["val"]:
        print(f"{k:16s}" + "".join(f"{results[s][k]['spearman_dcorrect']:>+19.3f} / {results[s][k]['proxy_gain_share']['0.3']:.3f}" for s in sets))
    print("->", out)


if __name__ == "__main__":
    main()
