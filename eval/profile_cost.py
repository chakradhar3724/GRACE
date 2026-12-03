#!/usr/bin/env python
"""Phase 2 cost profile: GFLOPs, latency and peak memory, per component and end to end.

Fixed protocol (use it for every cost number in the project):
  * one GPU type (record it), batch size 1 image, fp16 as in ProxyCLIP
  * text embeddings computed once at model build; excluded from timing
  * 20 warm-up runs, then --iters timed runs, torch.cuda.synchronize() around each
  * no data loading in the timed region (inputs are pre-made tensors of the protocol size)

Components (per image, all windows):
  trunk   CLIP layers 1..L-1 + last-block ln_1/qkv    (always paid)
  base    cheap head (NACLIP) + projection             (always paid)
  vfm     proxy VFM forward (DINO / DINOv2)            (paid per refined window)
  proxy   proxy attention + projection                 (paid per refined window)
End to end: refine none / all through the shared pipeline, plus the official ProxyCLIP
forward_slide (its per-window loop calls torch.cuda.empty_cache(), so it is slower than the
same computation batched: report both, compare methods using the shared pipeline).

    python eval/profile_cost.py --dataset voc21 --vfm dino
    python eval/profile_cost.py --size 448x896 --crop 224 --vfm dinov2
Writes <out>/cost_<dataset>_<vfm>.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
PROXY = REPO / "baselines" / "ProxyCLIP"

# typical post-resize input sizes under ProxyCLIP's pipeline (short side 336 or 448, 4:3 or 2:1)
PRESETS = {
    "voc21": ((336, 448), 336, 0.2, "voc21"), "voc20": ((336, 448), 336, 0.0, "voc20"),
    "context60": ((336, 448), 336, 0.15, "context60"), "context59": ((336, 448), 336, 0.0, "context59"),
    "coco_stuff": ((336, 448), 336, 0.0, "coco_stuff"), "coco_object": ((336, 448), 336, 0.25, "coco_object"),
    "ade20k": ((448, 597), 336, 0.0, "ade20k"), "cityscapes": ((448, 896), 224, 0.0, "city_scapes"),
}


class _Call(torch.nn.Module):
    """Wraps a closure for fvcore's tracer; the modules it uses must be registered so their
    weights are traced as parameters, not constants."""

    def __init__(self, fn, modules):
        super().__init__()
        self.fn = fn
        self.mods = torch.nn.ModuleList(modules)

    def forward(self, _):
        return tuple(_tensors(self.fn()))


def _tensors(obj):
    """All tensors inside fn's output (dataclasses, tuples, lists), so the tracer keeps them."""
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for o in obj:
            yield from _tensors(o)
    elif hasattr(obj, "__dataclass_fields__"):
        for k in obj.__dataclass_fields__:
            yield from _tensors(getattr(obj, k))


class _interp_by_size:
    """While tracing for FLOPs only: turn F.interpolate(scale_factor=s) into an explicit size.
    torch 1.13's JIT tracer fails on the scale_factor path (open_clip interpolate_pos_encoding).
    Outputs differ by sub-pixel resampling at most; FLOP counts of matmuls are unaffected."""

    def __enter__(self):
        import math
        import torch.nn.functional as F
        self.F, self.orig = F, F.interpolate

        def interp(input, size=None, scale_factor=None, mode="nearest", align_corners=None,
                   recompute_scale_factor=None, **kw):
            if size is None and scale_factor is not None:
                sf = scale_factor if isinstance(scale_factor, (tuple, list)) else [scale_factor] * (input.dim() - 2)
                size = [int(math.floor(float(d) * float(s))) for d, s in zip(input.shape[2:], sf)]
                scale_factor = None
            return self.orig(input, size=size, scale_factor=scale_factor, mode=mode,
                             align_corners=align_corners, **kw)
        F.interpolate = interp
        torch.nn.functional.interpolate = interp
        return self

    def __exit__(self, *exc):
        self.F.interpolate = self.orig
        return False


def count_flops(fn, modules=()):
    """'GFLOPs' of one fn() call in the convention papers use (fvcore: 1 multiply-add = 1 FLOP).

    Uses fvcore if installed (pip install fvcore; works on torch 1.13). Otherwise falls back to
    torch>=2.1 FlopCounterMode, which counts 2 FLOPs per multiply-add, so it is halved here.
    Softmax/normalisation are not counted by either; both count matmul/conv/einsum/bmm.
    """
    try:
        from fvcore.nn import FlopCountAnalysis
        fca = FlopCountAnalysis(_Call(fn, modules), (torch.zeros(1),))
        fca.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
        with _interp_by_size():       # torch 1.13's tracer rejects interpolate(scale_factor=...)
            return round(fca.total() / 1e9, 3)
    except ImportError:
        pass
    except Exception as e:            # never lose the timing numbers over a tracing problem
        print(f"WARN: fvcore FLOP count failed: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
        return None
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None
    with FlopCounterMode(display=False) as fc:
        fn()
    return round(fc.get_total_flops() / 2e9, 3)


def timed(fn, iters, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"ms_median": round(ts[len(ts) // 2], 2), "ms_p90": round(ts[int(len(ts) * 0.9)], 2),
            "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="voc21", choices=PRESETS)
    ap.add_argument("--size", help="override input HxW, e.g. 448x896")
    ap.add_argument("--crop", type=int, help="override window size")
    ap.add_argument("--vfm", default="dino", choices=["dino", "dinov2"])
    ap.add_argument("--clip", default="openai:ViT-B/16")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--window-batch", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(os.environ.get("PROJ", "."), "results", "phase2"))
    args = ap.parse_args()
    assert torch.cuda.is_available(), "profile on the GPU type used for every timing run"

    (h, w), crop, thd, stem = PRESETS[args.dataset]
    if args.size:
        h, w = map(int, args.size.lower().split("x"))
    crop = args.crop or crop

    os.chdir(PROXY)
    sys.path[:0] = [str(PROXY), str(REPO)]
    import custom_datasets  # noqa: F401
    from grace.segmentor import GraceSegmentation
    pretrained, arch = args.clip.split(":")
    model = GraceSegmentation(clip_type=pretrained, model_type=arch, vfm_model=args.vfm,
                              name_path=f"./configs/cls_{stem}.txt", slide_crop=crop, slide_stride=112,
                              prob_thd=thd, refine="all", max_window_batch=args.window_batch)
    pipe = model.pipeline
    mods = [pipe.visual, pipe.vfm]
    img = torch.randn(1, 3, h, w, device="cuda")
    meta = [dict(ori_shape=(h, w))]

    boxes = pipe.windows(h, w)
    crops = torch.cat([img[:, :, y1:y2, x1:x2] for (y1, y2, x1, x2) in boxes])
    n = len(boxes)
    with torch.no_grad():
        t = pipe.trunk(crops)
    comps = {
        "trunk": lambda: pipe.trunk(crops),
        "base": lambda: pipe.base(t),
        "vfm": lambda: pipe.vfm_features(crops),
        "proxy": lambda: pipe.refine(t, crops),   # includes vfm; proxy-only = proxy - vfm
    }
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "input_hw": [h, w],
           "crop": crop, "windows": n, "vfm": args.vfm, "clip": args.clip, "components": {}, "end_to_end": {}}
    with torch.no_grad():
        for k, fn in comps.items():
            res["components"][k] = {"gflops": count_flops(fn, mods), **timed(fn, args.iters)}
        c = res["components"]
        if c["proxy"]["gflops"] is not None and c["vfm"]["gflops"] is not None:
            c["proxy"]["gflops"] = round(c["proxy"]["gflops"] - c["vfm"]["gflops"], 3)
        c["proxy"]["ms_median"] = round(c["proxy"]["ms_median"] - c["vfm"]["ms_median"], 2)
        c["proxy"]["note"] = "proxy attention + projection only (vfm subtracted)"

        for mode in (False, True):
            fn = lambda: pipe.forward(img, refine=mode)
            res["end_to_end"][f"grace_refine_{'all' if mode else 'none'}"] = {"gflops": count_flops(fn, mods), **timed(fn, args.iters)}
        fn = lambda: model.forward_slide(img, meta, model.slide_stride, model.slide_crop)
        res["end_to_end"]["proxyclip_official_forward_slide"] = {"gflops": count_flops(fn, mods), **timed(fn, max(20, args.iters // 4))}

    e = res["end_to_end"]
    if e["grace_refine_all"]["gflops"] and e["grace_refine_none"]["gflops"]:
        res["max_saving_fraction_gflops"] = round(1 - e["grace_refine_none"]["gflops"] / e["grace_refine_all"]["gflops"], 3)
    res["max_saving_fraction_latency"] = round(1 - e["grace_refine_none"]["ms_median"] / e["grace_refine_all"]["ms_median"], 3)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"cost_{args.dataset}_{args.vfm}.json"
    f.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    print("->", f)


if __name__ == "__main__":
    main()
