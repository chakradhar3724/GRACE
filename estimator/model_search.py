#!/usr/bin/env python
"""Phase 5b: which estimator model is best? Laptop.
Every candidate: fit on TRAIN, pick epochs / early-stop on VAL, report on TEST (never seen).
  coco: train = est_train_* (+ coco_extra_* if present), val = est_val, test = oracle_coco
  ade:  train = ade_extra*_* minus an image-level 10% val, test = oracle_ade
Candidates: MLP (deployed now), wider/deeper MLPs, MLP seed ensembles, RankNet MLP, LightGBM, blends.

    python estimator/model_search.py results/phase4 coco --out results/phase5/search_coco.json
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load, gbt, gbt_predict, proxy_auc  # noqa: E402
from export import DROP, feats, report  # noqa: E402


def net_for(d_in, hidden, dropout):
    layers, d = [], d_in
    for i, h in enumerate(hidden):
        layers += [nn.Linear(d, h), nn.GELU()]
        if i == 0:
            layers.append(nn.Dropout(dropout))
        d = h
    return nn.Sequential(*layers, nn.Linear(d, 1))


def fit_mlp(Xtr, ytr, Xva, yva, hidden=(256, 64), dropout=0.2, epochs=60, lr=1e-3, wd=1e-3, loss="huber",
            seed=0, bs=512):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    tr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    va = torch.tensor((Xva - mu) / sd, dtype=torch.float32)
    scale = float(np.quantile(np.abs(ytr), 0.9)) or 1.0
    yt = torch.tensor(ytr / scale, dtype=torch.float32)
    net = net_for(tr.shape[1], hidden, dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    best, state = -1e9, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), generator=g)
        for s in range(0, len(tr), bs):
            idx = perm[s:s + bs]
            out, y = net(tr[idx]).squeeze(1), yt[idx]
            if loss == "huber":
                l = nn.functional.huber_loss(out, y, delta=1.0)
            else:                                            # rank: RankNet on in-batch pairs
                diff, lab = out[:, None] - out[None, :], (y[:, None] > y[None, :]).float()
                keep = y[:, None] != y[None, :]
                l = nn.functional.binary_cross_entropy_with_logits(diff[keep], lab[keep])
            opt.zero_grad()
            l.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            v = proxy_auc(net(va).squeeze(1).numpy(), yva)
        if v > best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return {"net": net, "mu": mu, "sd": sd}


def pred(m, X):
    with torch.no_grad():
        return m["net"](torch.tensor((X - m["mu"]) / m["sd"], dtype=torch.float32)).squeeze(1).numpy()


def z(s):
    return (s - s.mean()) / (s.std() + 1e-9)


def splits(root, ds):
    R = Path(root)
    if ds == "coco":
        tr = load([*sorted(R.glob("est_train_*")), *sorted(R.glob("coco_extra_*"))], DROP)
        va, te = load([R / "est_val"], DROP), load([R / "oracle_coco"], DROP)
        return (feats(tr), tr["dcorrect"]), (feats(va), va["dcorrect"]), te, len({k[0] for k in tr["keys"]})
    al = load(sorted(R.glob("ade_extra*_*")), DROP)
    te = load([R / "oracle_ade"], DROP)
    names = np.array([k[0] for k in al["keys"]])
    inner = np.array([zlib.crc32(("v" + n).encode()) % 10 == 0 for n in names])
    F, y = feats(al), al["dcorrect"]
    return (F[~inner], y[~inner]), (F[inner], y[inner]), te, len(set(names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("ds", choices=["coco", "ade"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    (Xtr, ytr), (Xva, yva), te, n_img = splits(a.root, a.ds)
    Xte = feats(te)
    print(f"{a.ds}: train {n_img} images / {len(ytr)} windows, val {len(yva)}, test {len(Xte)}", flush=True)
    res, S = {"train_images": n_img, "train_windows": int(len(ytr))}, {}

    def run(name, fn):
        if a.only and name not in a.only:
            return
        S[name] = fn()
        res[name] = report(S[name], te)
        print(name, res[name], flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")

    run("mlp", lambda: pred(fit_mlp(Xtr, ytr, Xva, yva), Xte))
    run("mlp_wide", lambda: pred(fit_mlp(Xtr, ytr, Xva, yva, hidden=(512, 128), dropout=0.3), Xte))
    run("mlp_deep", lambda: pred(fit_mlp(Xtr, ytr, Xva, yva, hidden=(512, 256, 64), dropout=0.3), Xte))
    run("mlp_reg", lambda: pred(fit_mlp(Xtr, ytr, Xva, yva, dropout=0.4, wd=1e-2), Xte))
    run("mlp_rank", lambda: pred(fit_mlp(Xtr, ytr, Xva, yva, loss="rank"), Xte))
    run("mlp_ens5", lambda: np.mean([z(pred(fit_mlp(Xtr, ytr, Xva, yva, seed=s), Xte)) for s in range(5)], 0))
    run("mlp_wide_ens5", lambda: np.mean([z(pred(fit_mlp(Xtr, ytr, Xva, yva, hidden=(512, 128), dropout=0.3,
                                                         seed=s), Xte)) for s in range(5)], 0))
    run("gbt", lambda: gbt_predict(gbt("reg", Xtr, ytr, Xva, yva), Xte))
    if "gbt" in S and "mlp_ens5" in S:
        run("blend_gbt_mlpens5", lambda: z(S["gbt"]) + S["mlp_ens5"])
    res["reference"] = {"entropy": report(te["entropy"], te), "oracle": report(te["dcorrect"], te)}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
