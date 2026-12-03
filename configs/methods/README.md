# configs/methods/

Phase 2 runs need no config files here: `eval/run_eval.py` loads the baseline repo's own dataset
config and sets the model from flags:

| Run | Command |
|---|---|
| Official ProxyCLIP | `--method proxyclip --vfm dino` |
| Official NACLIP | `--method naclip --pamr off` |
| Shared pipeline, always refine | `--method grace --refine all --tag all` |
| Shared pipeline, cheap head only | `--method grace --refine none --tag none` |
| Baseline selectors | `--method grace --refine entropy:0.3` / `margin:0.3` / `random:0.3` |

Learned-estimator settings (Phase 5) will be added here. Every timing run uses one GPU type.
