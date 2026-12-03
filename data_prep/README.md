# Phase 1: datasets

Everything lands in project storage (`$PROJ/data`), never in home. Set `PROJ` and `CODE` in
`paths.sh` first, and replace `<your-account>` in `slurm/phase1_*.sbatch`.

| Step | Command | Where it runs |
|---|---|---|
| 0. Prep env (once) | `bash data_prep/setup_prep_env.sh` | login node |
| 1. Download COCO, VOC, Context, ADE | `bash data_prep/download.sh` (in tmux) or `sbatch slurm/phase1_download.sbatch` | login node, or compute node if it has internet |
| 2. Download Cityscapes | `bash data_prep/download_cityscapes.sh` (asks for your login) | login node, interactive |
| 3. Convert, check, lists, pack | `sbatch slurm/phase1_prepare.sbatch` | CPU job |
| 4. Commit | `git add splits/ && git commit -m "Phase 1 file lists"` | home |

Steps 3's parts can be run alone:

```bash
bash data_prep/convert.sh coco_stuff coco_object      # independent steps; both read the raw COCO-Stuff maps
python data_prep/sanity_check.py --data $DATA --only ade20k --viz $PROJ/results/phase1_viz
python data_prep/make_file_lists.py --data $DATA --out splits
bash data_prep/pack.sh
```

## Expected val counts (`sanity_check.py` fails on any mismatch)

| Benchmark | Images | Label values on disk | Classes |
|---|---|---|---|
| VOC-21 / VOC-20 | 1,449 | 0–20 (+255) | 21 / 20 |
| Context-60 / Context-59 | 5,105 | 0–59 | 60 / 59 |
| COCO-Stuff | 5,000 | 0–170 (+255) | 171 |
| COCO-Object | 5,000 | 0–80 | 81 |
| ADE20K | 2,000 | 0–150 (0 = ignore) | 150 |
| Cityscapes | 500 | 0–18 (+255) | 19 |

## File lists (`splits/`)

All drawn from train splits, so no val image shapes the estimator design:

- `oracle_coco_stuff.txt`, `oracle_ade20k.txt`: 1,000 each, Phase 3 oracle study
- `estimator_train.txt` / `estimator_val.txt`: 19,000 / 1,000 COCO-Stuff train images, Phase 4

Lists are disjoint, seeded (2026) and protected from accidental overwrite.

## Things to verify on CCR

- COCO-Object converter: checked against ProxyCLIP @ 361e173. It needs mmcv 1.x helpers, which
  `data_prep/shims/mmcv` provides from mmengine for that one call.
- `trainval_merged.json` (Pascal Context): the documented link has been unreliable; use a mirror if it fails.
- Compute-node internet: `curl -sI https://www.google.com | head -1` in a debug job.
