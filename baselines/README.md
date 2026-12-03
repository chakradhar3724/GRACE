# baselines/

Official code is cloned here (git-ignored) at pinned commits by `setup_baselines.sh`, which also
caches every model weight so compute nodes never need internet.

| Method | Repository | Pinned commit | MMSeg | Role |
|---|---|---|---|---|
| ProxyCLIP | https://github.com/mc-lan/ProxyCLIP | `361e173` | 1.1.1 | expensive path; GRACE reuses its model loading, prompts, configs |
| NACLIP | https://github.com/sinahmr/NACLIP | `7f2bb0a` | 1.x | cheap head (ported into `grace/heads.py`) |
| SCLIP | https://github.com/wangf3014/SCLIP | `3608360` | 1.x | CLIP-only baseline |
| CLIP-DINOiser | https://github.com/wysoczanska/clip_dinoiser | `a954aae` | check (likely 0.x) | efficiency baseline, own env if needed |
| Trident | add in Phase 6 | | | SAM refiner experiment (f03) |

## What the code actually does (read at the pinned commits)

- **Both NACLIP and ProxyCLIP change only CLIP's last block**, and both use the same "reduced"
  block: custom attention + `out_proj`, no residual, no FFN, then `ln_post` and `proj`. So CLIP
  layers 1..L-1 and the last block's q/k/v are shared. A refined window costs one VFM pass + the
  proxy attention (a 576×576 or 1764×1764 softmax-matmul), nothing more.
- **ProxyCLIP's default VFM in `configs/base_config.py` is DINO ViT-B/8**, not DINOv2
  (`dinov2_vitb14_reg` is the other option in the code). Check which pair produced the paper's
  44.4 average and use that pair as the main one; `--vfm` switches it everywhere.
- **The two methods use different evaluation protocols.** The shared pipeline uses ProxyCLIP's
  for both heads, so `refine=none` will not match NACLIP's published numbers; explain the gap.

| Setting | ProxyCLIP | NACLIP |
|---|---|---|
| Window / stride | 336 / 112 (Cityscapes 224 / 112) | 224 / 112; VOC-20/21 whole image (no windows) |
| Short side | 336 (VOC, Context, COCO), 448 (ADE20K, Cityscapes) | 336 (Cityscapes 560) |
| Background threshold | VOC-21 0.2, Context-60 0.15, COCO-Object 0.25 | 0.1 |
| Post-processing | none | PAMR on by default in the class (off via `--pamr off`) |
| Precision / CLIP code | fp16, vendored open_clip | OpenAI `clip` package |
| Class names | `configs/cls_*.txt`, synonyms split by `; ` | own files, split by `, ` |

- ProxyCLIP's `forward_slide` runs windows one at a time and calls `torch.cuda.empty_cache()`
  after each; its DINO path also registers a new forward hook on every call. Both slow it down
  without changing results. Compare latency using the shared pipeline for every method, and
  report the official number separately (`profile_cost.py` does both).
- ProxyCLIP's `datasets/cvt_coco_object.py` needs mmcv 1.x helpers: see `data_prep/shims/mmcv`.

## Environment

ProxyCLIP pins torch 1.13.1, mmcv 2.0.1, mmsegmentation 1.1.1 and timm 0.4.12. timm 0.4.12 does
not import under torch 2.x (it uses `torch._six`), and ProxyCLIP imports it through `mae/`. So
build `$PROJ/envs/grace` from ProxyCLIP's `requirements.txt` (torch 1.13.1 + cu117 runs on A100,
not H100) and add `fvcore` for FLOP counting. Check NACLIP and SCLIP run in the same env.
