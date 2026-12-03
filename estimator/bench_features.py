#!/usr/bin/env python
"""Phase 4: check that estimator/features.py (fast) gives the same features as features_ref.py (the
version the training data was made with) on real images, and time both on the GPU.

    sbatch slurm/phase4_bench.sbatch coco_stuff --limit 100 --out $PROJ/results/phase4/bench
    python estimator/bench_features.py --dataset coco_stuff --data $LOCAL --limit 100

Timing: ref = to_pred(cheap merged logits) + features_ref (as logged in Phase 4 v1);
fast = features (argmax of the cheap merged logits inside). The merged logits themselves are the
pipeline's own merge and are not counted in either.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "gain_logging")]
import run as R  # noqa: E402


def main():
    args = R.parse_args()
    model, loader, names = R.build(args)
    from estimator import features as FN, features_ref as FR
    pipe = model.pipeline
    t_ref, t_new, t_nod, t_cheap, t_full, t_win, diffs = [], [], [], [], [], [], {}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            data = model.data_preprocessor(batch, False)
            img = data["inputs"]
            img = img[0][None] if isinstance(img, list) else img
            H, W = img.shape[-2:]
            for rep in range(2):                              # pipeline cost, cheap vs refine-all (rep 0 = warm-up)
                torch.cuda.synchronize(); c0 = time.perf_counter()
                res = pipe.forward(img, refine=False)
                torch.cuda.synchronize(); c1 = time.perf_counter()
                pipe.forward(img, refine=True)
                torch.cuda.synchronize(); c2 = time.perf_counter()
            t_cheap.append((c1 - c0) * 1e3); t_full.append((c2 - c1) * 1e3)
            base, boxes = res.base_logits, res.boxes
            N = len(boxes)
            im = R.Image(base, base, boxes, H, W, pipe)
            merged = im.merged(torch.zeros(N, dtype=torch.bool))
            args_ = (base, res.extras["pooled"], pipe.text, model.query_idx, boxes, H, W, model.logit_scale)
            for rep in range(2):                              # rep 0 = warm-up
                torch.cuda.synchronize(); t0 = time.perf_counter()
                a, ea = FR.window_features(*args_, R.to_pred(merged, model))
                torch.cuda.synchronize(); t1 = time.perf_counter()
                b, eb = FN.window_features(*args_, merged=merged)
                torch.cuda.synchronize(); t2 = time.perf_counter()
                FN.window_features(*args_)                     # without disagree_merged (dropped)
                torch.cuda.synchronize(); t3 = time.perf_counter()
            t_nod.append((t3 - t2) * 1e3)
            t_ref.append((t1 - t0) * 1e3); t_new.append((t2 - t1) * 1e3); t_win.append(N)
            for k in a:
                diffs[k] = max(diffs.get(k, 0.0), float((a[k] - b[k]).abs().max()))
            diffs["emb"] = max(diffs.get("emb", 0.0), float((ea - eb).abs().max()))
            if i == 0:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA,
                                                        torch.profiler.ProfilerActivity.CPU]) as prof:
                    FN.window_features(*args_); torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12), flush=True)
    t_ref, t_new, n = np.array(t_ref), np.array(t_new), np.array(t_win)
    t_nod, t_cheap, t_full = np.array(t_nod), np.array(t_cheap), np.array(t_full)
    out = {"dataset": args.dataset, "images": len(n), "windows": int(n.sum()),
           "gpu": torch.cuda.get_device_name(0),
           "ref_ms_per_window_median": round(float(np.median(t_ref / n)), 3),
           "fast_ms_per_window_median": round(float(np.median(t_new / n)), 3),
           "ref_ms_per_image_median": round(float(np.median(t_ref)), 3),
           "fast_ms_per_image_median": round(float(np.median(t_new)), 3),
           "fast_nodis_ms_per_window_median": round(float(np.median(t_nod / n)), 3),
           "fast_nodis_ms_per_image_median": round(float(np.median(t_nod)), 3),
           "pipeline_cheap_ms_per_image_median": round(float(np.median(t_cheap)), 2),
           "pipeline_refine_all_ms_per_image_median": round(float(np.median(t_full)), 2),
           "refine_ms_per_window_median": round(float(np.median((t_full - t_cheap) / n)), 2),
           "max_abs_diff": {k: float(f"{v:.3g}") for k, v in sorted(diffs.items(), key=lambda x: -x[1])}}
    print(json.dumps(out, indent=1), flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / f"bench_{args.dataset}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
