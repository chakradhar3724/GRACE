#!/usr/bin/env python
"""Thesis qualitative figures from the GRACE_DUMP files of slurm/jobs/thesis_qualitative.txt.

Each dump holds, for one image, the ground truth and the label maps of refine-none (cheap head), the GRACE
online gate at a 30 % budget, and refine-all (ProxyCLIP), plus the window boxes, the gate's decisions and scores.
The RGB images are extracted from the packed dataset tars on CCR (see --images).

Images are picked automatically by pixel accuracy (valid ground-truth pixels only):
  success  GRACE recovers most of the refine-all gain while refining few windows
  skip     refinement would barely help, and GRACE refines little
  failure  GRACE misses most of a large refine-all gain

    python analysis/qualitative.py --dumps <dir with <dataset>/dump/*.npz> --images <dir with the RGB files>
        -> analysis/figures/thesis_qualitative_{success,skip,failure}.png, results/thesis_qualitative.json
    python analysis/qualitative.py --dumps <dir> --list   # print the picked image paths (to extract them)
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASETS = ("voc21", "context59", "coco_stuff", "ade20k", "cityscapes")
NAMES = {"voc21": "VOC21", "context59": "Context59", "coco_stuff": "COCO-Stuff", "ade20k": "ADE20K",
         "cityscapes": "Cityscapes"}


def palette(n=256, seed=3):
    rng = np.random.default_rng(seed)
    p = rng.integers(40, 230, size=(n, 3)).astype(np.uint8)
    p[255] = 0
    return p


def acc(pred, gt):
    v = gt != 255
    return float((pred[v] == gt[v]).mean()) if v.any() else float("nan")


def load(dumps):
    items = []
    for ds in DATASETS:
        for f in sorted((Path(dumps) / ds / "dump").glob("*.npz")):
            d = dict(np.load(f))
            d["img_path"] = str(d["img_path"])
            a0, ag, aa = acc(d["pred_none"], d["gt"]), acc(d["pred_gate"], d["gt"]), acc(d["pred_all"], d["gt"])
            items.append({"ds": ds, "file": str(f), "img_path": d["img_path"], "acc_none": a0, "acc_gate": ag,
                          "acc_all": aa, "gain_all": aa - a0, "gain_gate": ag - a0,
                          "rate": float(d["refined"].mean()), "n_windows": int(len(d["refined"]))})
    return items


def pick(items, per_kind=4):
    """At most one image per dataset per kind, then fill up."""
    multi = [i for i in items if i["n_windows"] >= 3]
    kinds = {
        "success": sorted((i for i in multi if i["gain_all"] > 0.04 and i["rate"] <= 0.5),
                          key=lambda i: -(i["gain_gate"] / i["gain_all"] - i["rate"])),
        "skip": sorted((i for i in multi if abs(i["gain_all"]) < 0.005 and i["acc_none"] > 0.6),
                       key=lambda i: i["rate"]),
        "failure": sorted((i for i in multi if i["gain_all"] > 0.04),
                          key=lambda i: -(i["gain_all"] - i["gain_gate"])),
    }
    out = {}
    for k, lst in kinds.items():
        chosen, seen = [], set()
        for i in lst:
            if i["ds"] not in seen:
                chosen.append(i)
                seen.add(i["ds"])
            if len(chosen) == per_kind:
                break
        for i in lst:
            if len(chosen) == per_kind:
                break
            if i not in chosen:
                chosen.append(i)
        out[k] = chosen
    return out


def rel_image_path(p):
    """Path of the image inside the packed tars: drop the node-local scratch prefix."""
    for root in ("VOCdevkit", "coco_stuff164k", "ade", "cityscapes"):
        if f"/{root}/" in p:
            return p[p.index(f"/{root}/") + 1:]
    raise ValueError(p)


def figure(chosen, images, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    pal = palette()
    cols = ["Image", "Ground truth", "Cheap head (refine none)", "GRACE, 30 % budget", "Refine all (ProxyCLIP)",
            "Change from GRACE"]
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(2.6 * len(cols), 2.1 * len(chosen) + 0.4))
    axes = np.atleast_2d(axes)
    for r, it in enumerate(chosen):
        d = np.load(it["file"])
        gt = d["gt"]
        img = Image.open(Path(images) / rel_image_path(it["img_path"])).convert("RGB")
        img = np.asarray(img.resize(gt.shape[::-1]))
        sy, sx = gt.shape[0] / d["input_hw"][0], gt.shape[1] / d["input_hw"][1]
        v = gt != 255
        fixed = v & (d["pred_gate"] == gt) & (d["pred_none"] != gt)
        broken = v & (d["pred_gate"] != gt) & (d["pred_none"] == gt)
        missed = v & (d["pred_all"] == gt) & (d["pred_gate"] != gt) & ~broken
        ch = np.full(gt.shape + (3,), 235, np.uint8)
        ch[missed] = (245, 160, 40)
        ch[fixed] = (40, 170, 70)
        ch[broken] = (210, 40, 40)
        panels = [img, pal[gt], pal[d["pred_none"]], pal[d["pred_gate"]], pal[d["pred_all"]], ch]
        for c, p in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(p)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=8.5)
        for (y1, y2, x1, x2), ref in zip(d["boxes"], d["refined"]):
            if ref:
                axes[r, 3].add_patch(Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, fill=False,
                                               lw=1.6, ec="white"))
                axes[r, 3].add_patch(Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, fill=False,
                                               lw=0.8, ec="black", ls="--"))
        axes[r, 0].set_ylabel(f"{NAMES[it['ds']]}\n{it['acc_none']*100:.1f} / {it['acc_gate']*100:.1f} / "
                              f"{it['acc_all']*100:.1f}\nrefined {int(round(it['rate']*it['n_windows']))}/"
                              f"{it['n_windows']}", fontsize=7.5)
    fig.suptitle(title, fontsize=10)
    fig.text(0.5, 0.005, "Row label: pixel accuracy % (cheap / GRACE / refine all), windows refined by GRACE. "
             "Boxes: refined windows. Change map: green = fixed by GRACE, red = made wrong by GRACE, "
             "orange = refine-all would fix but GRACE skipped.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--images")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    items = load(a.dumps)
    chosen = pick(items)
    if a.list:
        for k, lst in chosen.items():
            for i in lst:
                print(i["ds"], rel_image_path(i["img_path"]))
        return
    titles = {"success": "GRACE refines the windows that matter",
              "skip": "Images where refinement would not help: GRACE mostly skips them",
              "failure": "Failure cases: refine-all gains that GRACE misses"}
    for k, lst in chosen.items():
        figure(lst, a.images, REPO / "analysis" / "figures" / f"thesis_qualitative_{k}.png", titles[k])
    summ = {"n_images": {ds: sum(i["ds"] == ds for i in items) for ds in DATASETS},
            "mean_rate": float(np.mean([i["rate"] for i in items])),
            "chosen": {k: [{x: i[x] for x in ("ds", "img_path", "acc_none", "acc_gate", "acc_all", "rate",
                                                "n_windows")} for i in lst] for k, lst in chosen.items()}}
    for i in [*summ["chosen"].values()]:
        for x in i:
            x["img_path"] = rel_image_path(x["img_path"])
    (REPO / "results" / "thesis_qualitative.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
