# GRACE working notes

**Gain-guided Refinement with Adaptive Conditional Execution** for efficient open-vocabulary
semantic segmentation. A lightweight estimator looks at the cheap CLIP-only prediction for each
sliding window and predicts how much DINOv2 (or SAM) refinement would improve it; only windows
worth the cost are refined.

All heavy computation runs on UB CCR. This repository holds code, configs, small file lists
and documentation; datasets and outputs live in CCR project storage (`$PROJ`).

## Layout

```
grace/
  README.md
  docs/            proposal, review notes, execution plan (open the .html in a browser)
  envs/            environment specs: model envs + grace-prep (dataset conversion)
  configs/
    datasets/      paths and class counts for the eight benchmarks
    methods/       base model, refiner, budget settings
  data/            mirror of the CCR data layout; empty locally (datasets are ~35 GB)
  data_prep/       Phase 1: download, convert, sanity_check.py, make_file_lists.py, pack.sh
  splits/          fixed oracle / estimator image lists (committed, never regenerated)
  baselines/       setup_baselines.sh clones NACLIP, SCLIP, ProxyCLIP, CLIP-DINOiser at pinned commits
  grace/           core: shared CLIP trunk, NACLIP + proxy heads, refine_mask pipeline, policies, MMSeg segmentor
  gain_logging/    Phase 3: base + refined per window, true gain g(w)
  estimator/       Phase 4: features, models, training
  gating/          Phase 5: budget / threshold policies, batched refinement, merge
  eval/            run_eval.py, profile_cost.py, mask_check.py, collect_results.py
  slurm/           one .sbatch per experiment type
  analysis/        notebooks; figures/ for exported plots
  tests/           equivalence tests against the official code (CPU)
  outputs/ results/ logs/   local placeholders; on CCR these point to $PROJ
```

## Phase status

| Phase | Weeks | Folder | Status |
|---|---|---|---|
| 0 CCR setup | 1 | `envs/` | done 2026-12-01: account `shamsadp`, env `grace` (torch 1.13.1+cu117), GPU test OK |
| 1 Datasets | 2–3 | `data_prep/`, `splits/` | done 2026-12-02: 8/8 sanity checks pass (Cityscapes added); lean packs 6.2 GB |
| 2 Baselines | 4–6 | `baselines/`, `grace/`, `eval/` | done 2026-12-02 on all 8 sets: ProxyCLIP/NACLIP reproduced; refine=all = ProxyCLIP exactly; see `docs/Phase0-3_Complete_Report.pdf` |
| 3 Oracle study + gate | 7–10 | `gain_logging/`, `analysis/` | done 2026-12-02: GO on COCO-Stuff and ADE20K (oracle keeps 80% of gain at 30% / 20% of windows; entropy ≈ random). Report: `docs/Phase3_Feasibility_Report.pdf`; see `docs/run_log.md`, `analysis/figures/phase3_*` |
| 4 Estimator | 11–13 | `estimator/` | first version 2026-12-02: GBT+embeddings keeps 53% of gain at 30% of windows on held-out COCO-Stuff (random 37%, entropy 29%, oracle 86%); on ADE20K needs ADE training images (800 images: 51% vs random 40%); features now 3 ms/image (0.4–1.4 ms/window) vs 22–24 ms to refine one window. See `docs/run_log.md`, `analysis/figures/phase4_*` |
| 5 Gated pipeline | 14–16 | `grace/policies.py`, `estimator/export_v2.py` | done 2026-12-04 (full val, V100): final estimators (5-MLP ensembles trained on all 116k COCO-Stuff / 19.2k ADE20K train images) keep 61% (COCO-Stuff) and 67% (ADE20K) of the refine-all gain at 30% of windows, 2.05x / 2.24x faster than refine-all (random 38% / 44%, entropy 21% / 29%); 95% / 99% at 70%. Estimators are per-dataset (COCO's does not transfer to ADE20K). See `docs/Phase0-5_Progress_Report.pdf`, `docs/run_log.md`, `analysis/figures/phase5*` |
| 6 Evaluation | 17–21 | `eval/`, `slurm/`, `estimator/lodo*.py` | in progress 2026-12-04: label-free (leave-one-domain-out) GRACE on all 8 sets keeps 53% of the refine-all gain at 30% of windows (entropy 30%, random 38%). Uniform cheaper refiners (DINO B/16, S/16) beat gating B/8, so GRACE now gates a cascade (B/16 everywhere, B/8 on selected windows) with estimators retrained on B/8-over-B/16 gains: 52% of that gap at 30% (random 36%, entropy 33%), best cascade on 7/8 sets. Uniform B/8 at stride 224 is a strong rival; run at stride 224 too, the GRACE cascade keeps 49% of the B/16->B/8 gap at 30% (random 36%) and fills the 24-65 ms range on the Pareto front for 7/8 sets (not Cityscapes). Non-transductive: an online threshold from the test windows seen so far matches target-calibrated thresholds (53% / 52% of the gain at 30%); per-image entropy is the strongest baseline (46%), beaten mainly on VOC and Context. 95% bootstrap CIs (Phase 6d): GRACE online minus per-image entropy +0.071 [0.049, 0.092] (gate) and +0.051 [0.019, 0.089] (cascade); Boundary IoU and FLOPs added (gate at 30% = 0.41 of refine-all FLOPs). External baseline CLIP-DINOiser (Phase 6e, reproduced within 1.3 mIoU of the paper): GRACE cascade at 30% beats it on Context, COCO and Cityscapes (+1.5 to +5.8 mIoU, CIs above 0), ties on VOC and ADE20K, at about 1.7x its FLOPs. See `docs/run_log.md`, `analysis/figures/phase6_*` |
| 7 Delivery | 22–26 | `docs/` | to do |

## Getting started on CCR

```bash
git clone https://github.com/chakradhar3724/GRACE.git ~/grace && cd ~/grace
# edit data_prep/paths.sh (PROJ) and <your-account> in slurm/*.sbatch
bash data_prep/setup_prep_env.sh
```

Then follow `data_prep/README.md`.
