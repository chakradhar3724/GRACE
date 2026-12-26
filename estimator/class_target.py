#!/usr/bin/env python
"""Class-balanced gain target (Phase 7 follow-up): helpers + the held-out development test. CCR, CPU.

Target. dcorrect counts pixels; mIoU averages classes. With I, P, L the dataset's per-class intersection, predicted and
label areas, U = P + L - I, the first-order mIoU change from refining window w alone is
    miou_gain(w) = 1/C * sum_c [ dI_c / U_c - I_c * (dP_c - dI_c) / U_c^2 ]
with I, U taken midway between refine none and refine all, on the SOURCE dataset the window comes from (training labels
only). dI, dP per window: class_deltas.npz (gain_logging/run.py --class-deltas).

Offline mIoU. miou_share() adds the logged dI, dP of the chosen windows to the refine-none areas. It ignores the
interaction of overlapping refined windows; at 100 % it is compared with the true refine-all mIoU ("additive_all").

Development test (train-split images only; no benchmark val image):
    fit on COCO-Stuff train logs (est_train) and on ADE20K train logs (ade_extra*), test on oracle_coco and oracle_ade
    -> 2 in-domain + 2 shifted cases. Same windows, features, seeds and network for every variant; only the target changes.
Variants: pixel (deployed target) | miou (class-balanced) | blend (mean of the two z-scored ensembles).
Rule, fixed before any result: take the better of miou / blend by mean offline mIoU share at 30 % over the 4 cases and
go on to the 8 benchmarks only if the mean paired image-bootstrap CI (4 cases) of variant - pixel is above 0.

    python estimator/class_target.py --fit coco --seed 0      # writes $R/phase7/dev/coco_0.npz
    python estimator/class_target.py --report                  # -> $R/phase7/dev.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lodo import DROP, feats  # noqa: E402
from train import load, spearman  # noqa: E402

R = Path(os.environ.get("PROJ", ".")) / "results"
B, CAP = 0.3, 40000
FIT = {"coco": ["est_train_*"], "ade": ["ade_extra_*", "ade_extra2_*"]}
TEST = ("oracle_coco", "oracle_ade")


def class_logs(dirs):
    """Concatenate class_deltas.npz + keys of several shards of ONE dataset."""
    import csv
    out, keys, nr, ni = {}, [], 0, 0
    for d in dirs:
        z = dict(np.load(Path(d) / "class_deltas.npz"))
        with open(Path(d) / "windows.csv") as f:
            keys += [(r["name"], int(r["win"])) for r in csv.DictReader(f)]
        z["row"], z["img"] = z["row"] + nr, z["img"] + ni
        nr, ni = len(keys), ni + len(z["L"])
        for k, v in z.items():
            out.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in out.items()}
    assert len(out["img"]) == len(keys)
    out["keys"] = keys
    return out


def miou_gain(c):
    I = (c["none_I"].sum(0) + c["all_I"].sum(0)) / 2.0
    P = (c["none_P"].sum(0) + c["all_P"].sum(0)) / 2.0
    U = P + c["L"].sum(0) - I
    ok = c["L"].sum(0) > 0
    a, b = np.where(ok, 1 / np.maximum(U, 1), 0), np.where(ok, I / np.maximum(U, 1) ** 2, 0)
    v = c["dI"] * a[c["cls"]] - (c["dP"] - c["dI"]) * b[c["cls"]]
    return 100 * np.bincount(c["row"], v, minlength=len(c["keys"])) / ok.sum()


def aligned(d, c):
    """Class logs re-ordered to the rows of an existing feature log d; returns miou_gain in d's order."""
    pos = {k: i for i, k in enumerate(c["keys"])}
    return miou_gain(c)[np.array([pos[k] for k in d["keys"]])]


def miou(I, P, L):
    U = P + L - I
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * np.nanmean(np.where(U > 0, I / U, np.nan), axis=-1)


def per_image(c, chosen):
    """Per-image class areas (n_img, C) after refining the chosen windows (additive approximation)."""
    I, P = c["none_I"].astype(np.int64).copy(), c["none_P"].astype(np.int64).copy()
    m = chosen[c["row"]]
    at = (c["img"][c["row"][m]], c["cls"][m])
    np.add.at(I, at, c["dI"][m]), np.add.at(P, at, c["dP"][m])
    return I, P


def topk(score, b=B):
    m = np.zeros(len(score), bool)
    m[np.argsort(-score, kind="stable")[:int(round(b * len(score)))]] = True
    return m


def miou_share(c, masks, boot=0, seed=0):
    """{name: share of the true refine-all mIoU gain}; with boot, also the resampled shares (same images for all)."""
    L = c["L"].astype(np.float64)
    A = {"none": (c["none_I"], c["none_P"]), "all": (c["all_I"], c["all_P"]), **{k: per_image(c, m) for k, m in masks.items()}}
    A = {k: (i.astype(np.float64), p.astype(np.float64)) for k, (i, p) in A.items()}
    rng = np.random.default_rng(seed)
    W = np.ones((1, len(L)))
    if boot:
        W = np.concatenate([W, rng.multinomial(len(L), np.full(len(L), 1 / len(L)), size=boot)])
    M = {k: miou(W @ i, W @ p, W @ L) for k, (i, p) in A.items()}
    S = {k: (M[k] - M["none"]) / (M["all"] - M["none"]) for k in masks}
    return {k: float(v[0]) for k, v in S.items()}, {k: v[1:] for k, v in S.items()}, {k: float(M[k][0]) for k in ("none", "all")}


def fit(dom, seed):
    import torch
    from lodo_export import fit_split
    from model_search import pred
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", torch.get_num_threads())))
    src = [p for pat in FIT[dom] for p in sorted((R / "phase4").glob(pat))]
    d = load(src, DROP)
    y = {"pixel": d["dcorrect"], "miou": aligned(d, class_logs([R / "phase7" / p.name for p in src]))}
    idx = np.random.default_rng(0).permutation(len(d["keys"]))[:CAP]
    X = feats(d, "full")[idx]
    del d
    T = {t: feats(load([R / "phase4" / t], DROP), "full") for t in TEST}
    out = {}
    for v, t in y.items():
        m = fit_split(X, t[idx] / t.std(), seed, hidden=(512, 128), dropout=0.3)
        out.update({f"{v}|{k}": pred(m, x) for k, x in T.items()})
    (R / "phase7/dev").mkdir(parents=True, exist_ok=True)
    np.savez(R / f"phase7/dev/{dom}_{seed}.npz", **out)


def report():
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    res, diffs = {"budget": B, "cases": {}}, {"miou": [], "blend": []}
    for t in TEST:
        d = load([R / "phase4" / t], DROP)
        c = class_logs([R / "phase7" / t])
        assert c["keys"] == d["keys"]
        g = miou_gain(c)
        for dom in FIT:
            files = sorted((R / "phase7/dev").glob(f"{dom}_[0-9].npz"))
            F = [np.load(f) for f in files]
            s = {v: sum(z(f[f"{v}|{t}"]) for f in F) / len(F) for v in ("pixel", "miou")}
            s["blend"] = (z(s["pixel"]) + z(s["miou"])) / 2
            n = np.bincount(c["img"])
            masks = {**{k: topk(v) for k, v in s.items()}, "oracle_pixel": topk(d["dcorrect"]), "oracle_miou": topk(g),
                     "additive_all": np.ones(len(g), bool)}
            for r in range(3):
                masks[f"random{r}"] = topk(np.random.default_rng(r).random(len(g)))
            order = np.lexsort((-d["entropy"], c["img"]))
            rank = np.empty(len(g))
            rank[order] = np.arange(len(g)) - np.r_[0, np.cumsum(n)[:-1]][c["img"][order]]
            masks["entropy_per_image"] = rank < np.round(B * n[c["img"]])
            pt, bs, ends = miou_share(c, masks, boot=1000)
            name = f"{dom} -> {t[7:]}"
            row = {"members": len(F), "mIoU none/all": [round(x, 2) for x in ends.values()],
                   "share": {k: round(v, 4) for k, v in pt.items()},
                   "entropy_rate": round(float(masks["entropy_per_image"].mean()), 3),
                   "spearman_with_miou_gain": {k: round(spearman(v, g), 3) for k, v in s.items()}}
            for v in diffs:
                x = bs[v] - bs["pixel"]
                diffs[v].append(x)
                row[f"{v} - pixel ci95"] = [round(float(q), 4) for q in np.percentile(x, [2.5, 97.5])]
            res["cases"][name] = row
            print(name, json.dumps(row, indent=1), flush=True)
    # images of the two test sets are independent; the two cases on one test set share their resamples
    res["mean"] = {v: {"diff": round(float(np.mean([r["share"][v] - r["share"]["pixel"] for r in res["cases"].values()])), 4),
                       "ci95": [round(float(q), 4) for q in np.percentile(np.mean(x, 0), [2.5, 97.5])]} for v, x in diffs.items()}
    best = max(res["mean"], key=lambda v: res["mean"][v]["diff"])
    res["decision"] = {"best": best, "go": res["mean"][best]["ci95"][0] > 0}
    print(json.dumps({k: res[k] for k in ("mean", "decision")}, indent=1))
    (R / "phase7/dev.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", choices=list(FIT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else fit(a.fit, a.seed)
