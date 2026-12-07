#!/usr/bin/env python
"""Phase 6d: GFLOPs per image (torch.profiler on the first 50 val images, matmul + conv, FLOPs = 2 x MACs).

Reads results/phase6/runs/flops/<dataset>/<run>/metrics.json (GRACE_FLOPS=1 runs). Measured gated and cascade
costs are linear in the refine rate r (checked: online_0.3 and cascade_online_0.3 match to 0.1 GFLOPs), so
  gate(r) = none + r (all - none),   cascade(r) = b16all + r (all - b16all).
Writes results/phase6/flops.json with the costs at r = 0.3 and ratios to refine-all.

    python analysis/phase6d_flops.py
"""
import json
from pathlib import Path

R = Path("results/phase6/runs/flops")
DS = ["voc21", "voc20", "context60", "context59", "coco_stuff", "coco_object", "ade20k", "cityscapes"]


def main():
    out = {}
    for ds in DS:
        g = {r: json.loads((R / ds / r / "metrics.json").read_text()) for r in
             ("none", "all", "b16all", "online_0.3", "cascade_online_0.3")}
        n, a, b = (g[r]["gflops"]["mean"] for r in ("none", "all", "b16all"))
        for r, lo in (("online_0.3", n), ("cascade_online_0.3", b)):
            lin = lo + g[r]["refine_rate"] * (a - lo)
            assert abs(lin - g[r]["gflops"]["mean"]) < 0.5, (ds, r, lin, g[r]["gflops"]["mean"])
        gate, casc = n + 0.3 * (a - n), b + 0.3 * (a - b)
        out[ds] = {"cheap_head": round(n, 1), "uniform_B16": round(b, 1), "uniform_B8": round(a, 1),
                   "gate_B8@0.3": round(gate, 1), "cascade@0.3": round(casc, 1),
                   "gate@0.3 / B8": round(gate / a, 3), "cascade@0.3 / B8": round(casc / a, 3)}
        print(ds, out[ds])
    Path("results/phase6/flops.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
