#!/usr/bin/env python
"""Phase 3 oracle study: per-window gain of refinement and budget-accuracy curves.

One job per dataset (1,000 oracle images from a TRAIN split, splits/oracle_*.txt). Everything
heavy stays in RAM / on the GPU; only small tables go to project storage (it is nearly full).

Pass 1 (GPU, model): every window of every image goes through both heads (refine=all). Kept in
  RAM: the low-resolution logits of both heads (fp16), the ground truth, a small image copy.
  Per window it records
    acc_base, acc_ref   pixel accuracy of the window's own prediction inside the window
                        (the plan's definition; g_win = acc_ref - acc_base)
    dcorrect            change in correctly labelled pixels of the WHOLE merged image when only
                        this window is refined (overlaps and the final resize included)
    entropy, margin     the cheap selectors, computed from the base logits only
  plus cheap features for Phase 4.
Pass 2 (GPU, no model): global budgets 0 %, 10 %, ..., 100 % of all windows, chosen by
    oracle      top dcorrect          (true gain in the merged output)
    oracle_acc  top g_win             (true gain, window-local definition of the plan)
    entropy     top mean entropy      margin  lowest mean top-2 margin
    random      3 seeds
  For each (selector, budget) the merged predictions are rebuilt exactly as the shared pipeline
  merges them and scored like MMSeg's IoUMetric (dataset mIoU, aAcc).
  Self-check: budget 100 % must reproduce the pass-1 refine=all mIoU, budget 0 % refine=none.

    python gain_logging/run.py --dataset coco_stuff --data $LOCAL --limit 20      # debug
    python gain_logging/run.py --dataset ade20k --data $LOCAL
Writes $PROJ/results/phase3/<dataset>/{windows.csv, curves.json, summary.json, examples/*.png}

Phase 4 additions
  --features      also compute the estimator features (estimator/features.py): scalar columns in
                  windows.csv, embeddings in emb.npy (float16, one row per window, same order)
  --stream        no pass 2 and nothing kept in RAM (for the 19,000-image estimator_train list);
                  writes windows.csv (+ emb.npy) only. --shard i/n takes every n-th image from i.
  --scores CSV    extra selectors for pass 2: a CSV with columns name, win and one column per
                  selector (higher = refine first), e.g. the trained estimator's predictions.
    python gain_logging/run.py --dataset coco_stuff --data $LOCAL --split splits/estimator_train.txt \
        --features --stream --shard 0/4 --out $PROJ/results/phase4/est_train_0

Phase 6: --val logs a benchmark's own val set (all 8: voc21 voc20 context60 context59 coco_stuff coco_object
  ade20k cityscapes; image lists splits/val_<dataset>.txt), for leave-one-dataset-out estimators.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
PROXY = REPO / "baselines" / "ProxyCLIP"

# dataset -> (ProxyCLIP config stem, folder under --data, image dir, label dir, split file)
DATASETS = {
    "coco_stuff": ("coco_stuff164k", "coco_stuff164k", "images/train2017", "annotations/train2017",
                   "oracle_coco_stuff.txt"),
    "ade20k": ("ade20k", "ade/ADEChallengeData2016", "images/training", "annotations/training",
               "oracle_ade20k.txt"),
}
# --val: a benchmark's own val set, paths as in its ProxyCLIP config (Phase 6); split splits/val_<dataset>.txt
VAL = {
    "voc21": ("voc21", "VOCdevkit/VOC2012"), "voc20": ("voc20", "VOCdevkit/VOC2012"),
    "context60": ("context60", "VOCdevkit/VOC2010"), "context59": ("context59", "VOCdevkit/VOC2010"),
    "coco_stuff": ("coco_stuff164k", "coco_stuff164k"), "coco_object": ("coco_object", "coco_stuff164k"),
    "ade20k": ("ade20k", "ade/ADEChallengeData2016"), "cityscapes": ("city_scapes", "cityscapes"),
}
BUDGETS = [round(0.1 * i, 1) for i in range(11)]
RANDOM_SEEDS = (0, 1, 2)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(set(DATASETS) | set(VAL)))
    ap.add_argument("--val", action="store_true", help="use the benchmark's val set (paths from its config)")
    ap.add_argument("--data", default=os.environ.get("DATA"), help="root holding the unpacked tars")
    ap.add_argument("--split", help="override the image list (default splits/oracle_<dataset>.txt)")
    ap.add_argument("--vfm", default="dino", choices=["dino", "dinov2"])
    ap.add_argument("--clip", default="openai:ViT-B/16")
    ap.add_argument("--limit", type=int, default=0, help="first N images only (debug)")
    ap.add_argument("--n-examples", type=int, default=12, help="top / worst windows to render")
    ap.add_argument("--out", help="default $PROJ/results/phase3/<dataset>[_<vfm>]")
    ap.add_argument("--base-arch", help="cascade gains (Phase 6): the 'unrefined' window is the proxy output of this "
                    "cheaper DINO (e.g. dino_vitb16) instead of the cheap head; dcorrect = gain of B/8 over it. "
                    "Features and window scores still come from the cheap head (what a policy sees)")
    ap.add_argument("--features", action="store_true", help="log Phase 4 estimator features")
    ap.add_argument("--stream", action="store_true", help="pass 1 only, keep nothing in RAM")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th image starting at i")
    ap.add_argument("--class-deltas", action="store_true", help="also write class_deltas.npz: per window the change in "
                    "per-class intersection / predicted area when only it is refined, and per image the class areas of "
                    "refine none / all (what mIoU is computed from)")
    ap.add_argument("--scores", help="CSV (name, win, <selector>...) of extra pass-2 selectors")
    return ap.parse_args()


# ---------------------------------------------------------------------------- model + data
def build(args):
    os.chdir(PROXY)
    sys.path[:0] = [str(PROXY), str(REPO)]
    import custom_datasets  # noqa: F401
    import grace.segmentor  # noqa: F401
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmseg.registry import MODELS
    init_default_scope("mmseg")

    if args.val:
        (stem, sub), img_dir, split = VAL[args.dataset], None, f"val_{args.dataset}.txt"
    else:
        stem, sub, img_dir, ann_dir, split = DATASETS[args.dataset]
    cfg = Config.fromfile(str(PROXY / "configs" / f"cfg_{stem}.py"))
    split_file = Path(args.split) if args.split else REPO / "splits" / split
    if not split_file.is_absolute():
        split_file = REPO / split_file          # build() has already chdir-ed into the ProxyCLIP checkout
    names = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
    si, sn = (int(x) for x in args.shard.split("/"))
    names = names[si::sn]
    if args.limit:
        names = names[:args.limit]
    ann = Path(os.environ.get("SLURMTMPDIR", "/tmp")) / f"phase3_{args.dataset}_{si}of{sn}_list.txt"
    ann.write_text("\n".join(names) + "\n")

    ds = cfg.test_dataloader.dataset
    ds.data_root = str(Path(args.data) / sub)
    if img_dir is not None:                    # --val keeps the config's own val paths
        ds.data_prefix = dict(img_path=img_dir, seg_map_path=ann_dir)
    ds.ann_file = str(ann)
    cfg.test_dataloader.num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    loader = Runner.build_dataloader(cfg.test_dataloader)

    m = cfg.model
    pretrained, arch = args.clip.split(":")
    m.update(type="GraceSegmentation", clip_type=pretrained, model_type=arch, vfm_model=args.vfm,
             refine="all", max_window_batch=32)
    model = MODELS.build(m).cuda().eval()
    if args.base_arch:
        low = torch.hub.load("facebookresearch/dino:main", args.base_arch).half().cuda().eval()
        model.vfm_low = low.requires_grad_(False)
    return model, loader, names


# ---------------------------------------------------------------------------- helpers
class Scorer:
    """Dataset-level intersect / union accumulation, as mmseg IoUMetric."""

    def __init__(self, num_classes, ignore=255):
        self.C, self.ignore = num_classes, ignore
        self.I = torch.zeros(num_classes, dtype=torch.float64)
        self.P = torch.zeros(num_classes, dtype=torch.float64)
        self.L = torch.zeros(num_classes, dtype=torch.float64)

    def add(self, pred, label):
        m = label != self.ignore
        p, l = pred[m], label[m]
        self.I += torch.bincount(p[p == l], minlength=self.C)[:self.C].double().cpu()
        self.P += torch.bincount(p, minlength=self.C)[:self.C].double().cpu()
        self.L += torch.bincount(l, minlength=self.C)[:self.C].double().cpu()

    def result(self):
        U = self.P + self.L - self.I
        iou = self.I / U
        iou[U == 0] = float("nan")
        return {"mIoU": round(float(np.nanmean(iou.numpy())) * 100, 3),
                "aAcc": round(float(self.I.sum() / self.L.sum()) * 100, 3)}


def to_pred(logits, model):
    """(Q, h, w) merged logits -> (h, w) class map; ProxyCLIP's postprocess_result."""
    p = (logits.float() * model.logit_scale).softmax(0)
    qi = model.query_idx
    C = int(qi.max()) + 1
    if C != len(qi):
        p = torch.stack([p[qi == c].max(0).values for c in range(C)])
    pred = p.argmax(0)
    pred[p.max(0).values < model.prob_thd] = 0
    return pred


def window_scores(base, logit_scale):
    """Cheap per-window statistics from base logits (N, Q, gh, gw)."""
    p = (base.float() * logit_scale).softmax(1)
    ent = -(p * p.clamp_min(1e-12).log()).sum(1)          # (N, gh, gw)
    top2 = p.topk(2, dim=1).values
    marg = top2[:, 0] - top2[:, 1]
    flat = ent.flatten(1)
    arg = p.argmax(1).flatten(1)
    ncls = torch.tensor([len(torch.unique(a)) for a in arg])
    # share of grid cells whose 4-neighbour differs (a cheap boundary density)
    a2 = p.argmax(1)
    edge = ((a2[:, 1:, :] != a2[:, :-1, :]).float().mean((1, 2)) + (a2[:, :, 1:] != a2[:, :, :-1]).float().mean((1, 2))) / 2
    return {
        "entropy": flat.mean(1), "ent_q50": flat.median(1).values, "ent_q90": flat.quantile(0.9, dim=1),
        "margin": marg.flatten(1).mean(1), "maxprob": p.max(1).values.flatten(1).mean(1),
        "n_classes": ncls.float(), "edge_density": edge,
    }


class Image:
    """Upsampled per-window logits of one image and everything needed to re-merge them."""

    def __init__(self, base, refined, boxes, H, W, pipe):
        self.boxes, self.H, self.W = boxes, H, W
        y1, y2, x1, x2 = boxes[0]
        h, w = y2 - y1, x2 - x1
        l, r, t, b = pipe._padsize(h, w)
        size = (h + t + b, w + l + r)

        def up(low):
            # upsample in the logits' own dtype (fp16), as the pipeline does, then accumulate in fp32
            u = F.interpolate(low, size=size, mode="bilinear").float()
            return u[:, :, t:t + h, l:l + w]
        self.base_up = up(base)          # (N, Q, h, w)
        self.delta = up(refined) - self.base_up
        Q = base.shape[1]
        self.base_sum = base.new_zeros((Q, H, W), dtype=torch.float32)
        self.count = base.new_zeros((1, H, W), dtype=torch.float32)
        for n, (a, b_, c, d) in enumerate(boxes):
            self.base_sum[:, a:b_, c:d] += self.base_up[n]
            self.count[:, a:b_, c:d] += 1

    def merged(self, mask):
        s = self.base_sum.clone()
        for n in mask.nonzero().flatten().tolist():
            a, b_, c, d = self.boxes[n]
            s[:, a:b_, c:d] += self.delta[n]
        return s / self.count

    def window_pred(self, n, refined, model):
        u = self.base_up[n] + (self.delta[n] if refined else 0)
        return to_pred(u, model)


def final_pred(merged, ori, model):
    return to_pred(F.interpolate(merged[None], size=ori, mode="bilinear")[0], model)


def topk_mask(score, frac):
    n = len(score)
    k = int(round(frac * n))
    m = np.zeros(n, dtype=bool)
    if k:
        m[np.argsort(-score, kind="stable")[:k]] = True
    return m


def spearman(a, b):
    from scipy.stats import spearmanr, pearsonr
    return {"spearman": round(float(spearmanr(a, b).correlation), 4),
            "pearson": round(float(pearsonr(a, b)[0]), 4)}


PALETTE = np.random.default_rng(3).integers(0, 255, (256, 3)).astype(np.uint8)
PALETTE[255] = 0


def render(path, title, img, gt, pb, pr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.8))
    for a, im, t in zip(ax, [img, PALETTE[gt], PALETTE[pb], PALETTE[pr]], ["image", "ground truth", "base (cheap)", "refined"]):
        a.imshow(im)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------------- main
def main():
    args = parse_args()
    assert not args.base_arch or args.stream, "--base-arch is pass-1 only (use --stream)"
    t0 = time.time()
    model, loader, names = build(args)
    pipe = model.pipeline
    C = int(model.query_idx.max()) + 1
    out = Path(args.out or Path(os.environ.get("PROJ", ".")) / "results" / "phase3" /
               (args.dataset + ("" if args.vfm == "dino" else f"_{args.vfm}")))
    out.mkdir(parents=True, exist_ok=True)
    if not args.stream:
        (out / "examples").mkdir(exist_ok=True)
    if args.features:
        sys.path.insert(0, str(REPO))
        from estimator.features import window_features
        embs, feat_ms = [], []
    CLIP_MEAN = torch.tensor([122.771, 116.746, 104.094]).view(3, 1, 1)
    CLIP_STD = torch.tensor([68.501, 66.632, 70.323]).view(3, 1, 1)

    # ------------------------------------------------ pass 1
    store, rows = [], []
    cd = {k: [] for k in ("row", "cls", "dI", "dP")}             # sparse, --class-deltas
    areas = {k: [] for k in ("none_I", "none_P", "all_I", "all_P", "L")}
    direct = {"all": Scorer(C), "none": Scorer(C)}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            data = model.data_preprocessor(batch, False)
            img = data["inputs"]
            img = img[0][None] if isinstance(img, list) else img
            ds = data["data_samples"][0]
            gt = ds.gt_sem_seg.data[0].long().cuda()             # (H0, W0), original size
            ori = tuple(ds.metainfo["ori_shape"][:2])
            H, W = img.shape[-2:]
            res = pipe.forward(img, refine=True)
            base, refined, boxes = res.base_logits, res.refined_logits, res.boxes
            ibase = base
            if args.base_arch:
                # same windows refined by the cheaper DINO = the cascade's starting point
                hi, pipe.vfm = pipe.vfm, model.vfm_low
                try:
                    ibase = pipe.forward(img, refine=True).refined_logits
                finally:
                    pipe.vfm = hi
            im = Image(ibase, refined, boxes, H, W, pipe)
            gt_r = F.interpolate(gt[None, None].float(), size=(H, W), mode="nearest")[0, 0].long()

            # whole-image predictions: none, all, and "only window n refined"
            N = len(boxes)
            none_pred = final_pred(im.merged(torch.zeros(N, dtype=torch.bool)), ori, model)
            all_pred = final_pred(im.merged(torch.ones(N, dtype=torch.bool)), ori, model)
            direct["none"].add(none_pred, gt)
            direct["all"].add(all_pred, gt)
            # pipeline's own merge must agree with the re-merge (exactness check)
            if i < 5:
                own = final_pred(res.merged[0], ori, model)
                agree = float((own == all_pred).float().mean())
                print(f"re-merge vs pipeline merge, image {i}: {agree:.6f} pixels agree", flush=True)
                assert agree > 0.9999, f"re-merge differs from pipeline merge ({agree:.6f})"
            valid = gt != 255
            correct_none = int(((none_pred == gt) & valid).sum())
            if args.class_deltas:
                bc = lambda t: torch.bincount(t, minlength=C)[:C].int().cpu().numpy()
                g_ = gt[valid]
                for tag, pr_ in (("none", none_pred[valid]), ("all", all_pred[valid])):
                    areas[f"{tag}_I"].append(bc(g_[pr_ == g_]))
                    areas[f"{tag}_P"].append(bc(pr_))
                areas["L"].append(bc(g_))
            sc = window_scores(base, model.logit_scale)
            if args.features:
                torch.cuda.synchronize()
                tf0 = time.time()
                # disagree_merged is left at 0: dropping it did not change the estimator (run_log, Phase 4)
                # and it was 2/3 of the feature cost; pass merged=im.merged(...) to log it again.
                fs, emb = window_features(base, res.extras["pooled"], pipe.text, model.query_idx, boxes, H, W,
                                          model.logit_scale)
                torch.cuda.synchronize()
                feat_ms.append((time.time() - tf0) * 1000 / N)
                embs.append(emb.half().cpu().numpy())
                sc = {**sc, **{f"f_{k}": v for k, v in fs.items()}}
            for n, (y1, y2, x1, x2) in enumerate(boxes):
                g = gt_r[y1:y2, x1:x2]
                v = g != 255
                nv = int(v.sum())
                pb = im.window_pred(n, False, model)
                pr = im.window_pred(n, True, model)
                acc_b = float(((pb == g) & v).sum()) / max(nv, 1)
                acc_r = float(((pr == g) & v).sum()) / max(nv, 1)
                one = torch.zeros(N, dtype=torch.bool)
                one[n] = True
                p1 = final_pred(im.merged(one), ori, model)
                dcorrect = int(((p1 == gt) & valid).sum()) - correct_none
                if args.class_deltas:
                    ch = valid & (p1 != none_pred)
                    new, old, gc = p1[ch], none_pred[ch], gt[ch]
                    dI, dP = bc(gc[new == gc]) - bc(gc[old == gc]), bc(new) - bc(old)
                    assert int(dI.sum()) == dcorrect and int(dP.sum()) == 0
                    nz = np.flatnonzero((dI != 0) | (dP != 0))
                    cd["row"].append(np.full(len(nz), len(rows), dtype=np.int32))
                    cd["cls"].append(nz.astype(np.int16)), cd["dI"].append(dI[nz]), cd["dP"].append(dP[nz])
                rows.append({
                    "img": i, "name": names[i], "win": n, "n_windows": N, "y1": y1, "y2": y2, "x1": x1, "x2": x2,
                    "H": H, "W": W, "valid_win": nv, "valid_img": int(valid.sum()),
                    "acc_base": round(acc_b, 5), "acc_ref": round(acc_r, 5), "g_win": round(acc_r - acc_b, 5),
                    "dcorrect": dcorrect,
                    **{k: round(float(v_[n]), 5) for k, v_ in sc.items()},
                })
            if args.stream:
                del im
                if i % 500 == 0:
                    print(f"pass1 {i}/{len(names)}  {time.time() - t0:.0f}s", flush=True)
                continue
            small = ((img[0].cpu().float() * CLIP_STD + CLIP_MEAN).clamp(0, 255).byte().permute(1, 2, 0)).numpy()
            store.append({"base": base.half().cpu(), "refined": refined.half().cpu(), "boxes": boxes,
                          "H": H, "W": W, "ori": ori, "gt": gt.byte().cpu(), "gt_r": gt_r.byte().cpu(), "img": small})
            del im
            if i % 100 == 0:
                print(f"pass1 {i}/{len(names)}  {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    n_img = len({r["img"] for r in rows})
    print(f"pass 1 done: {n_img} images, {len(rows)} windows, {t1 - t0:.0f}s", flush=True)

    with open(out / "windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if args.class_deltas:
        np.savez_compressed(out / "class_deltas.npz", **{k: np.concatenate(v) for k, v in cd.items()},
                            **{k: np.stack(v) for k, v in areas.items()}, img=np.array([r["img"] for r in rows]))
    if args.features:
        np.save(out / "emb.npy", np.concatenate(embs))
        fm = {"feature_ms_per_window_median": round(float(np.median(feat_ms)), 3),
              "feature_ms_per_window_mean": round(float(np.mean(feat_ms)), 3),
              "gpu": torch.cuda.get_device_name(0)}
        (out / "feature_cost.json").write_text(json.dumps(fm, indent=1) + "\n")
        print("feature cost", fm, flush=True)
    if args.stream:
        d_all, d_none = direct["all"].result(), direct["none"].result()
        (out / "summary.json").write_text(json.dumps({
            "dataset": args.dataset, "split": args.split, "shard": args.shard, "images": n_img,
            "windows": len(rows), "refine_none": d_none, "refine_all": d_all,
            "seconds": round(t1 - t0), "gpu": torch.cuda.get_device_name(0),
            "slurm_job": os.environ.get("SLURM_JOB_ID")}, indent=2) + "\n")
        print("->", out)
        return

    # ------------------------------------------------ pass 2: selectors x budgets
    M = len(rows)
    col = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
    tiny = np.random.default_rng(12345).random(M) * 1e-9         # deterministic tie-break
    selectors = {
        "oracle": col("dcorrect") + tiny,
        "oracle_acc": col("g_win") + tiny,
        "entropy": col("entropy") + tiny,
        "margin": -col("margin") + tiny,
    }
    for s in RANDOM_SEEDS:
        selectors[f"random{s}"] = np.random.default_rng(s).random(M)
    extra = []
    if args.scores:
        with open(args.scores) as f:
            srows = list(csv.DictReader(f))
        cols = [k for k in srows[0] if k not in ("name", "win")]
        lut = {(r["name"], int(r["win"])): r for r in srows}
        missing = [(r["name"], r["win"]) for r in rows if (r["name"], r["win"]) not in lut]
        assert not missing, f"{len(missing)} windows have no score, e.g. {missing[:3]}"
        for k in cols:
            selectors[k] = np.array([float(lut[(r["name"], r["win"])][k]) for r in rows]) + tiny
            extra.append(k)
        print("extra selectors:", extra, flush=True)
    configs = [(s, b) for s in selectors for b in BUDGETS]
    masks = {(s, b): topk_mask(sc, b) for s, sc in selectors.items() for b in BUDGETS}
    scorers = {c: Scorer(C) for c in configs}
    win_of_img = {}
    for j, r in enumerate(rows):
        win_of_img.setdefault(r["img"], []).append(j)

    with torch.no_grad():
        for i, rec in enumerate(store):
            js = win_of_img[i]
            im = Image(rec["base"].cuda(), rec["refined"].cuda(), rec["boxes"], rec["H"], rec["W"], pipe)
            gt = rec["gt"].cuda().long()
            cache = {}
            for c in configs:
                m = masks[c][js]
                key = m.tobytes()
                if key not in cache:
                    cache[key] = final_pred(im.merged(torch.from_numpy(m)), rec["ori"], model)
                scorers[c].add(cache[key], gt)
            del im
            if i % 200 == 0:
                print(f"pass2 {i}/{len(store)}  {time.time() - t1:.0f}s", flush=True)

    curves = {}
    for (s, b), sc in scorers.items():
        curves.setdefault(s, {})[str(b)] = {**sc.result(), "n_refined": int(masks[(s, b)].sum())}
    # random: mean over seeds
    curves["random"] = {}
    for b in BUDGETS:
        vals = [curves[f"random{s}"][str(b)] for s in RANDOM_SEEDS]
        curves["random"][str(b)] = {k: round(float(np.mean([v[k] for v in vals])), 3) for k in ("mIoU", "aAcc")}
        curves["random"][str(b)]["mIoU_std"] = round(float(np.std([v["mIoU"] for v in vals])), 3)

    # ------------------------------------------------ summary + go / no-go
    d_all, d_none = direct["all"].result(), direct["none"].result()
    check = {"refine_all_direct": d_all["mIoU"], "refine_all_curve": curves["oracle"]["1.0"]["mIoU"],
             "refine_none_direct": d_none["mIoU"], "refine_none_curve": curves["oracle"]["0.0"]["mIoU"]}
    check["ok"] = abs(check["refine_all_direct"] - check["refine_all_curve"]) < 1e-6 and \
        abs(check["refine_none_direct"] - check["refine_none_curve"]) < 1e-6
    gap = d_all["mIoU"] - d_none["mIoU"]

    def retained(s, b):
        return (curves[s][str(b)]["mIoU"] - d_none["mIoU"]) / gap if gap > 0 else float("nan")

    table = {s: {str(b): round(retained(s, b), 4) for b in BUDGETS}
             for s in ("oracle", "oracle_acc", "entropy", "margin", "random", *extra)}
    # go criterion 1: smallest budget <= 50 % at which the oracle keeps >= 80 % of the gain
    b80 = next((b for b in BUDGETS if b <= 0.5 and retained("oracle", b) >= 0.8), None)
    crit1 = b80 is not None
    bref = b80 if crit1 else 0.5
    ent_gap = round(curves["oracle"][str(bref)]["mIoU"] - curves["entropy"][str(bref)]["mIoU"], 3)
    crit2 = ent_gap >= 0.5
    g = col("dcorrect")
    summary = {
        "dataset": args.dataset, "vfm": args.vfm, "images": len(store), "windows": M,
        "windows_per_image": round(M / len(store), 2),
        "refine_none": d_none, "refine_all": d_all, "headroom_mIoU": round(gap, 3), "self_check": check,
        "gain_distribution": {
            "dcorrect": {"improve": round(float((g > 0).mean()), 4), "same": round(float((g == 0).mean()), 4),
                         "worse": round(float((g < 0).mean()), 4)},
            "g_win": {"improve": round(float((col("g_win") > 0).mean()), 4), "same": round(float((col("g_win") == 0).mean()), 4),
                      "worse": round(float((col("g_win") < 0).mean()), 4)},
            "share_of_total_positive_gain_in_top": {
                f"{int(q * 100)}%": round(float(np.sort(g)[::-1][:max(1, int(q * M))].clip(0).sum() / max(g.clip(0).sum(), 1)), 4)
                for q in (0.1, 0.2, 0.3, 0.4, 0.5)},
        },
        "correlation_with_dcorrect": {k: spearman(col(k), g) for k in ("entropy", "margin", "maxprob", "n_classes", "edge_density")},
        "correlation_with_g_win": {k: spearman(col(k), col("g_win")) for k in ("entropy", "margin")},
        "extra_selectors_spearman_with_dcorrect": {k: spearman(selectors[k], g) for k in extra},
        "retained_share_of_gain": table,
        "go_no_go": {
            "criterion_1_oracle_keeps_80pct_at_<=50pct": crit1, "oracle_budget_for_80pct": b80,
            "criterion_2_entropy_trails_oracle_by_>=0.5": crit2, "entropy_gap_at_budget": ent_gap,
            "budget_used_for_criterion_2": bref, "GO": bool(crit1 and crit2),
        },
        "seconds": {"pass1": round(t1 - t0), "pass2": round(time.time() - t1)},
        "gpu": torch.cuda.get_device_name(0), "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    (out / "curves.json").write_text(json.dumps(curves, indent=1) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ------------------------------------------------ examples: top and worst windows
    order = np.argsort(-g, kind="stable")
    picks = [("top", j) for j in order[:args.n_examples]] + [("worst", j) for j in order[::-1][:args.n_examples]]
    with torch.no_grad():
        for rank, (kind, j) in enumerate(picks):
            r = rows[j]
            rec = store[r["img"]]
            im = Image(rec["base"].cuda(), rec["refined"].cuda(), rec["boxes"], rec["H"], rec["W"], pipe)
            pb = im.window_pred(r["win"], False, model).cpu().numpy()
            pr = im.window_pred(r["win"], True, model).cpu().numpy()
            y1, y2, x1, x2 = r["y1"], r["y2"], r["x1"], r["x2"]
            render(out / "examples" / f"{kind}_{rank % args.n_examples:02d}_{r['name']}_w{r['win']}.png",
                   f"{kind} | {r['name']} window {r['win']} | dcorrect {r['dcorrect']:+d} px | "
                   f"acc {r['acc_base']:.3f} -> {r['acc_ref']:.3f} | entropy {r['entropy']:.3f}",
                   rec["img"][y1:y2, x1:x2], rec["gt_r"][y1:y2, x1:x2].numpy(), pb, pr)
            del im
    print(json.dumps(summary, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
