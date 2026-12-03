#!/usr/bin/env python
"""Phase 2 mask checks with the real weights, in one process, on real images.

A. refine=all vs official ProxyCLIP forward_slide (same model object, same inputs):
   per-image max |logit diff|, and share of pixels whose argmax agrees. Pass: agreement > 99.9%.
B. refine=none head vs official NACLIP (its own `clip` package, reduced arch, naclip attention,
   std 5, no PAMR) on identical windows: cosine similarity of the normalised patch features.
   Pass: mean cosine > 0.999. Text prompts are excluded on purpose: the shared pipeline uses
   ProxyCLIP's class-name files for both heads, NACLIP uses its own.

    python eval/mask_check.py --images $DATA/VOCdevkit/VOC2012/JPEGImages --n 50 --vfm dino
Writes <out>/mask_check_<vfm>.json and exits 1 if a check fails.
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
PROXY = REPO / "baselines" / "ProxyCLIP"
NACLIP_DIR = REPO / "baselines" / "NACLIP"
MEAN = torch.tensor([122.771, 116.746, 104.094]).view(1, 3, 1, 1)
STD = torch.tensor([68.501, 66.632, 70.323]).view(1, 3, 1, 1)


def load_image(path, short=336):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = short / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float()
    return ((x - MEAN) / STD).cuda()


def load_naclip_clip():
    """Import NACLIP's vendored `clip` package under another name (ProxyCLIP has open_clip)."""
    spec = importlib.util.spec_from_file_location("naclip_clip", NACLIP_DIR / "clip" / "__init__.py",
                                                  submodule_search_locations=[str(NACLIP_DIR / "clip")])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["naclip_clip"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of .jpg images (e.g. VOC val JPEGImages)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--vfm", default="dino", choices=["dino", "dinov2"])
    ap.add_argument("--short", type=int, default=336)
    ap.add_argument("--window-batch", type=int, default=32,
                    help="1 = windows one at a time like the official loop (isolates fp16 batching noise)")
    ap.add_argument("--out", default=os.path.join(os.environ.get("PROJ", "."), "results", "phase2"))
    args = ap.parse_args()

    paths = sorted(Path(args.images).glob("*.jpg"))[: args.n]
    os.chdir(PROXY)
    sys.path[:0] = [str(PROXY), str(REPO)]
    import custom_datasets  # noqa: F401
    from grace.segmentor import GraceSegmentation
    model = GraceSegmentation(clip_type="openai", model_type="ViT-B/16", vfm_model=args.vfm,
                              name_path="./configs/cls_voc21.txt", refine="all",
                              max_window_batch=args.window_batch)
    pipe = model.pipeline

    # ---- A: refine=all vs official ProxyCLIP
    agree, maxdiff = [], []
    with torch.no_grad():
        for p in paths:
            img = load_image(p, args.short)
            meta = [dict(ori_shape=img.shape[2:])]
            official = model.forward_slide(img, meta, model.slide_stride, model.slide_crop)
            ours = pipe.forward(img, refine=True).merged
            ours = F.interpolate(ours, size=img.shape[2:], mode="bilinear")
            maxdiff.append(float((official.float() - ours.float()).abs().max()))
            agree.append(float((official.argmax(1) == ours.argmax(1)).float().mean()))
    a = {"images": len(paths), "pixel_agreement_mean": float(np.mean(agree)),
         "pixel_agreement_min": float(np.min(agree)), "max_abs_logit_diff": float(np.max(maxdiff))}
    a["pass"] = a["pixel_agreement_mean"] > 0.999

    # ---- B: NACLIP head vs official NACLIP on the same windows
    nclip = load_naclip_clip()
    net, _ = nclip.load("ViT-B/16", device="cuda", jit=False)
    net.visual.set_params("reduced", "naclip", 5.0)
    cos = []
    with torch.no_grad():
        for p in paths:
            img = load_image(p, args.short)
            boxes = pipe.windows(*img.shape[2:])
            crops = torch.cat([img[:, :, y1:y2, x1:x2] for (y1, y2, x1, x2) in boxes])
            theirs = net.encode_image(crops.to(net.dtype), return_all=True)[:, 1:]
            theirs = theirs / theirs.norm(dim=-1, keepdim=True)
            ours = pipe.features(pipe.base_tokens(pipe.trunk(crops)))
            cos.append(float((theirs.float() * ours.float()).sum(-1).mean()))
    b = {"images": len(paths), "cosine_mean": float(np.mean(cos)), "cosine_min": float(np.min(cos))}
    b["pass"] = b["cosine_mean"] > 0.999

    res = {"vfm": args.vfm, "window_batch": args.window_batch, "A_refine_all_vs_proxyclip": a, "B_base_head_vs_naclip": b,
           "gpu": torch.cuda.get_device_name(0)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"mask_check_{args.vfm}_wb{args.window_batch}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    sys.exit(0 if a["pass"] and b["pass"] else 1)


if __name__ == "__main__":
    main()
