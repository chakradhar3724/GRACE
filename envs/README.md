# envs/

Environments are created in CCR project storage (`$PROJ/envs`), never in home.

| Env | Used for | Created by |
|---|---|---|
| `grace-prep` | dataset download / conversion (Phase 1) | `data_prep/setup_prep_env.sh` |
| `grace` | NACLIP, SCLIP, ProxyCLIP, GRACE: ProxyCLIP's `requirements.txt` (torch 1.13.1+cu117, mmcv 2.0.1, mmseg 1.1.1, timm 0.4.12) + `fvcore` | Phase 0, task c03 |
| `grace-mmseg0` | CLIP-DINOiser, if it needs MMSeg 0.x / mmcv-full | Phase 2, only if required |

Export each finished env with `conda env export --no-builds > envs/<name>.yml` and commit it.

Source `envs/env_vars.sh` in every job: it puts model caches (torch.hub, HF) in project storage.
