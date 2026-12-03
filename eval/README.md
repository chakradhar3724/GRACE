# eval/

| Script | Purpose |
|---|---|
| `run_eval.py` | one evaluation run (official baseline or shared pipeline) -> `metrics.json` |
| `profile_cost.py` | GFLOPs / latency / memory per component and end to end, fixed protocol |
| `mask_check.py` | real-weight checks: refine=all vs official ProxyCLIP, NACLIP head vs official NACLIP |
| `collect_results.py` | Phase 2 table: reproduced vs published, mask checks, cost |

Later phases add boundary IoU, small-object mIoU and budget-accuracy curves here.
