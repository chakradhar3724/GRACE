# CCR run log (Phases 0–2)

Chronological notes kept while running; the morning PDF report is built from this.

## 2026-12-01

- 15:37 User opened an SSH ControlMaster to vortex (user `cpeddave`); all commands reuse it.
- Discovery: Slurm account `shamsadp` (partitions debug, general-compute, scavenger);
  GPUs on general-compute: 24 A100-PCIe-40GB, 4 H100, 16 V100. No conda module.
- **Blocker:** group storage `/projects/academic/shamsadp` 965 GB / 1 TB (34 GB free, shared
  by ~5 people); home 21 / 25 GB. Plan needed ~100 GB. User chose "lean" over a quota request.
- Lean redesign: everything big happens on node-local scratch inside the job; only val sets
  and the Phase 3/4 train subsets are packed back (~10 GB). `paths.sh` now honours DATA/RAW/
  PACKED/TOOLS overrides; `download.sh` gains DROP_RAW=1; `pack.sh` rewritten to pack only
  val ids + split subsets; new `slurm/phase1_lean.sbatch`. One env (`grace`) replaces
  `grace-prep` + `grace` to save ~3 GB.
- Mistake: a `du` over the whole group folder (965 GB) hung for 2 min; stopped it.
- Test job 26967236 (A100 node cpn-c04-33): A100 OK, driver 580; node-local scratch
  `/scratch/<jobid>` 880 GB disk, 811 GB free, 427 MB/s. Mistake: the internet test used
  `curl`, which compute nodes do not have; rerun with `wget`.
- Env build, attempt 1: `conda config --set pkgs_dirs` is invalid (it is a list). Fixed with
  `CONDA_PKGS_DIRS` env var (also avoids touching ~/.condarc).
- Attempt 2 never ran: my `sed` edit of the script broke on a quote; redone with an exact edit.
- Attempt 3: `detail-api` (Pascal Context converter) needs Cython at build time; added
  `pip install cython` + `--no-build-isolation`.
- ProxyCLIP's `requirements.txt` is not installable as is (numpy 2.0 with torch 1.13, horovod,
  a bogus `skimage` line, pip `myutils` shadowing its own module): pinned a working subset in
  `envs/setup_grace_env.sh`.
- Attempt 4: `detail` imports `skimage`; added scikit-image. Env OK: torch 1.13.1+cu117,
  mmcv 2.0.1, mmseg 1.1.1, timm 0.4.12, numpy 1.26.4. Size: miniforge 0.6 GB + env 4.3 GB.
- Compute-node internet confirmed (2nd test job 26968712, wget): github, pypi, HF, VOC OK.
  All dataset + weight URLs checked: OK except **Pascal Context `trainval_merged.json`**
  (codalabuser blob is dead; the Detail API's own download.py points to the same dead host).
- Fix: `data_prep/context_from_mat.py` builds the same labels from the original Stanford
  release (`trainval.tar.gz`, 10,103 .mat files + labels.txt) using MMSeg's own 459→59 mapping
  table; split from VOC2010 ImageSets/Main {train,val}. Verified locally: the 60 mapped names
  match ProxyCLIP's `cls_context60.txt` in order (0 differences). Final check = reproduced
  Context-60 mIoU vs published 35.3.
- Filled `configs/published.yaml` from the arXiv papers (ProxyCLIP Table 1/2, NACLIP Table 1
  no-PAMR row, SCLIP Table 1 no-PAMR). ProxyCLIP main = DINO ViT-B/8, avg 42.3 (the "44.4" in
  the proposal does not match any ViT-B/16 row; check where it came from).
- Cityscapes: user has no cityscapes-dataset.com account yet → deferred. Lean script ready
  (`data_prep/download_cityscapes.sh`, val only, ~1.5 GB kept).
- 16:2x Submitted Phase 1 lean job 26969440. Started baselines setup on the login node.
- Phase 2 prep: baselines cloned at pinned commits, all weights cached (DINO B/8, DINOv2
  B/14-reg, open_clip + clip ViT-B/16). **Equivalence tests on CCR: 12/12 passed** (torch 1.13).
- Cost profile job 26970214 submitted (synthetic inputs; no data needed).
- **Mistake:** Phase 1 job 26969440 FAILED after 24 min: COCO train (18 GB) downloaded fine,
  then `unzip: command not found` on compute nodes (my test job checked curl/wget, not unzip).
  The download was lost with the node-local scratch. Fix: `unzip` installed into the conda env
  (and added to setup_grace_env.sh); resubmitted.
- **Phase 1 done** (job 26970244, 28 min, node-local NVMe, peak 30 GB used of 880 GB).
  Sanity check 7/7 passed: VOC 1449, Context 5105 (labels 0..59), COCO-Stuff 5000 (0..170),
  COCO-Object 5000 (0..80), ADE20K 2000 (0..150). Context fallback produced 4998 train / 5105 val,
  matching the official split sizes. File lists (seed 2026): oracle_coco_stuff 1000
  (sha1 4a0e853cd5), oracle_ade20k 1000 (f92fecd8b2), estimator_train 19000 (c8b477b93e),
  estimator_val 1000 (d6f71dabf2). Packed: 5.0 GB total (val sets 1.67 GB + train subsets 3.4 GB).
- Mistake: submitted the debug eval with a stray argument; cancelled within seconds, resubmitted
  as 26970397 (array 0,7,11,12,19 = proxyclip/naclip/grace-all/grace-none/sclip on VOC21, 20 imgs).
- **Mistake:** debug eval 26970397 — all 5 tasks failed in <40 s: mmengine 0.8.4 calls
  `yapf.FormatCode(verify=...)`, removed in yapf 0.40.2 (pip pulled 0.43). My env check only
  imported packages and never built a Runner. Fix: pin `yapf==0.40.1` (env + setup script);
  resubmitted as 26970440.
- Debug eval 26970440 (20 VOC images each): all 5 OK. proxyclip 47.19 vs grace refine=all 47.21
  mIoU (0.33 vs 0.12 s/img: the official per-window loop + empty_cache is ~2.7x slower);
  naclip 37.24, grace refine=none 37.05, sclip 46.72.
- Submitted full array 26970465 (22 runs, max 8 at once) and mask checks 26970466.
- Mask check 26970466: **B (NACLIP head vs official NACLIP) PASS**, cosine 1.0000 (min 0.99996).
  **A (refine=all vs official ProxyCLIP, DINO) 99.870 % pixel agreement**, just under my 99.9 %
  threshold; max |logit diff| 0.0044. Hypothesis: fp16 noise from batching 32 windows vs the
  official one-at-a-time loop. Test: rerun with --window-batch 1 (added to mask_check.py).
- **Mistake / environment bug:** DINOv2 crashed — torch.hub pulls dinov2 `main`, which since
  2025-06-11 calls F.scaled_dot_product_attention (torch ≥ 2.0 only). Fix: cached hub code
  pinned to 4d83ffd (2025-05-19); setup_baselines.sh now does this. Tested: loads, runs.
- Queue: A100s heavily contended ("Priority"). Accuracy jobs now accept A100|V100 (GPU type
  does not change mIoU; latency/profile job stays A100-exclusive). Mask checks rerun: 26970478.
- **Mask checks 26970478 (V100), 50 VOC val images:**
  | VFM | window batch | A: pixel agreement (mean / min) | max abs logit diff | B: NACLIP cosine |
  |---|---|---|---|---|
  | DINO B/8 | 1 | 1.00000 / 1.00000 | 0.0000 | 1.000002 |
  | DINO B/8 | 32 | 0.99860 / 0.99589 | 0.0026 | 1.000002 |
  | DINOv2 B/14-reg | 1 | 1.00000 / 1.00000 | 0.0000 | 1.000002 |
  | DINOv2 B/14-reg | 32 | 0.99842 / 0.99543 | 0.0061 | 1.000002 |
  → With one window at a time the shared pipeline is **bit-identical** to official ProxyCLIP;
  batching 32 windows only changes fp16 summation order (≈0.15 % of pixels flip at near-ties).
  My 99.9 % threshold for the batched mode was too strict for fp16; the job "FAILED" only on
  that threshold. Decision: keep batching (2.7x faster) and judge by full-set mIoU (|Δ| ≤ 0.1).
- Scheduling: the A100-exclusive profile job was estimated to start **Dec 4** (`--exclusive`
  needs a whole 2-GPU node). Resubmitted as 26970486 without `--exclusive` (1 dedicated A100;
  the node's other GPU may be in use, noted as a caveat for latency). Eval array limits cut
  8 h→3 h and 64→32 GB so backfill can place them sooner.
- **Mistake:** profile job 26970486 crashed in FLOP counting: torch 1.13's JIT tracer (used by
  fvcore) fails on `F.interpolate(scale_factor=...)` inside open_clip's pos-embedding resize.
  My local tests used torch 2.9, where tracing works. Fix: during FLOP counting only, convert
  scale_factor to an explicit size (`_interp_by_size`); any other tracing error now records
  gflops=null instead of killing the timing run. Debug test 26970501 (A40) OK.
  A40, VOC preset (336×448), GFLOPs: trunk 77.6, base 1.5, DINO-B/8 415.5, proxy 13.1;
  refine none 79.1 vs all 507.8 → max saving 84 % (DINOv2: 79.1 vs 193.1 → 59 %).
  Official ProxyCLIP forward_slide 506.3 GFLOPs (same compute) but 66.8 ms vs 51.9 ms batched.
- Final A100 profile resubmitted: 26970503.
- **A100 cost profile 26970503 done** (10 min, cpn-c04-33, all FLOPs counted, 0 warnings).
- First full results (V100): ProxyCLIP VOC21 **61.24** vs published 61.3 (−0.06 ✓);
  Context60 **36.70** vs 35.3 (**+1.40**, gap). Suspect: my Stanford-.mat Context labels differ
  from the Detail JSON ("PASCAL in Detail" relabelled some regions; JSON not obtainable — no
  mirror on HF/Kaggle/OpenDataLab/ModelScope). Diagnostic: if NACLIP/SCLIP Context60 are also
  ~+1.4 above their papers, the shift is the label source, not the code.
- **Full evaluation array 26970465: 22/22 COMPLETED** (V100s, 1–24 min each). Table in
  results/phase2/phase2_table.md. Key facts:
  - ProxyCLIP reproduces the paper on 6/7 sets within ±0.06 (VOC21 61.24, VOC20 80.33,
    COCO-Stuff 26.53, COCO-Object 37.54, ADE 20.17), Context59 +0.22, Context60 +1.40.
  - NACLIP (no PAMR) reproduces within ±0.02 on VOC21/COCO-Stuff/ADE; Context60 +1.17.
  - SCLIP: VOC21 +0.53, ADE +0.36, Context60 +2.20.
  - All three methods are high on Context60 only, Context59 (background excluded) is +0.22
    → the shift is the background labelling of my Stanford-.mat Context labels, not the code.
  - **Shared pipeline refine=all = official ProxyCLIP to 0.00 mIoU on all 4 sets** (despite the
    0.15 % pixel flips from fp16 batching).
  - refine=none (NACLIP head under ProxyCLIP protocol) vs official NACLIP: VOC21 −4.19, Ctx60
    −0.80, COCO-Stuff +0.21, ADE +0.80 — protocol differences (VOC whole-image vs windows,
    background threshold 0.2 vs 0.1, 336 vs 224 windows).
  - Headroom GRACE targets (refine all − none): VOC21 +6.54, Ctx60 +4.13, COCO-Stuff +3.02,
    ADE +1.95 mIoU, for 84 % of the GFLOPs (DINO B/8) / 59 % (DINOv2).
- Storage used: 11 GB in group project (group now 977 GB / 1 TB); home unchanged.

## 2026-12-02

- 13:08 User ran the Cityscapes script in tmux on login2; first login attempt "Bad credentials"
  (the script removes a stored file on failure). A second attempt (user, login1 tab) logged in,
  stored the login in ~/.local/share/cityscapesscripts/credentials.json and started downloading.
- I re-started the script in the login2 tmux; it reused the stored login. That run was
  interrupted at 699 MB of 11 GB (13:14), and a rerun failed on "file already exists".
- **Mistake:** I deleted the partial zips (13:15) and restarted in the background (setsid nohup,
  log logs/cityscapes_download.log) without checking login1. The user's login1 download was
  still writing the same file; it failed at 98 % with OSError 521 (file deleted under it).
  Lesson: processes on other login nodes are invisible to pgrep on this one; check every login
  node (or use a lock file) before deleting shared files.
- Background run finished (13:59): both zips pass `unzip -t`, val extracted, zips deleted.
- **Mistake:** MMSeg's cityscapes.py converter converted all 500 val polygons, then crashed
  listing gtFine/train (never extracted in the lean design). Fix: script now creates empty
  train/ and test/ first. Finished by hand: sanity check OK (500 images, labels 0..18, 19 classes),
  cityscapes_val.tar 1.2 GB, temp folder removed.
- Stored Cityscapes credentials file deleted at the user's request (14:00); folder empty.
- Cityscapes eval tasks 22–25 submitted: job 26983745.
- **Cityscapes evals 26983745: 4/4 COMPLETED** (V100). ProxyCLIP 38.07 (published 38.1, −0.03),
  NACLIP no-PAMR 35.49 (35.5, −0.01), grace refine=all 38.07 (= ProxyCLIP, 0.00),
  grace refine=none 33.52 → headroom +4.55. Phase 2 now covers all 8 benchmarks (26 runs).
- Final report: docs/Phase0-2_Final_Report.pdf.

## Phase 3 (started 2026-12-02, after the user's go-ahead)

- Design (storage is ~22 GB free): one job per dataset keeps all per-window logits in RAM and
  computes every selector x budget curve on the GPU; only small tables are written
  (`gain_logging/run.py`, `slurm/phase3_oracle.sbatch`, plots `analysis/phase3_plots.py`).
  Two gain definitions: g_win (window-local pixel-accuracy gain, the plan's) and dcorrect
  (change in correct pixels of the merged full-resolution image when only that window is
  refined). Selectors: oracle (dcorrect), oracle_acc (g_win), entropy, margin, random x3;
  global budgets 0..100 % of all windows; scoring = MMSeg IoUMetric over the dataset.
- Debug 26984554/5 (20 images each, A40): stopped by my exactness check, re-merge agreed with
  the pipeline on 99.90 % of pixels: I upsampled the fp16 window logits in fp32, the pipeline
  in fp16. Fixed (upsample in fp16, accumulate in fp32), threshold raised to 99.99 %.
- Debug 26984575/6: re-merge = pipeline merge 100.0000 % on all checked images; 0 %/100 %
  self-checks pass; ~1 min per 20 images.
- Full runs submitted: 26984587 (coco_stuff), 26984588 (ade20k), 1,000 oracle train images each.

### Phase 3 full results (2026-12-02; jobs 26984587 coco_stuff 11 min, 26984588 ade20k 17 min; self_check ok on both)
| | COCO-Stuff (1000 train imgs, 2551 windows) | ADE20K (1000 train imgs, 7450 windows) |
|---|---|---|
| refine none / all mIoU | 24.31 / 28.00 (headroom +3.69) | 18.42 / 20.73 (headroom +2.31) |
| windows improve / worse (dcorrect) | 78% / 22% | 70% / 29% |
| positive gain in top 30% of windows | 75% | 80% |
| oracle budget for 80% of gain | 30% | 20% |
| oracle best point | 28.63 @ 80% (above refine-all) | 21.29 @ 60% (above refine-all) |
| entropy gap to oracle at that budget | 2.14 mIoU | 1.35 mIoU |
| entropy Spearman vs dcorrect | -0.14 | -0.03 |
**GO on both criteria, both datasets.** Entropy and top-2 margin do no better than random (slightly worse), so the
cheap confidence signals do not find the windows that gain; a learned selector (Phase 4) is needed. Refining only the
oracle-chosen windows beats refining everything, because ~25% of windows get worse when refined.
Figures: analysis/figures/phase3_{coco_stuff,ade20k}_{curves,gain_hist,entropy_vs_gain}.png; data: results/phase3/.

Phase 3 feasibility report (6 pages) for the go/no-go meeting: docs/Phase3_Feasibility_Report.pdf (source docs/report/Phase3_Feasibility_Report.html).

Complete Phase 0-3 report (14 pages, short + detailed per phase): docs/Phase0-3_Complete_Report.pdf (source docs/report/Phase0-3_Complete_Report.html). Supersedes Phase0-2_Final_Report.pdf.

## Phase 4: benefit estimator, first version (2026-12-02)

Feature jobs 26986193-99 (V100): 34 scalars + 1024-d embedding per window from the cheap pass only.
Train 19k COCO-Stuff images (48,825 windows, estimator_train, 4 shards), select on estimator_val (2,527 windows),
test on oracle_coco (held out) and oracle_ade (cross-dataset). Models trained on the Mac: `estimator/train.py`,
outputs in results/phase4/models/. Real mIoU curves: jobs 26986246-48 (`run.py --scores`), self_check ok,
results/phase4/curves_{val,oracle_coco,oracle_ade}, figures analysis/figures/phase4_*_curves.png.

Share of the refine-all gain kept (mIoU) when refining 10/20/30/50% of windows:

| set | selector | 10% | 20% | 30% | 50% | Spearman w/ dcorrect |
|---|---|---|---|---|---|---|
| oracle_coco (24.30 -> 28.00) | oracle | 0.42 | 0.65 | 0.86 | 1.10 | 1 |
| | gbt_reg_emb | 0.19 | 0.38 | 0.53 | 0.76 | 0.44 |
| | mlp_reg | 0.18 | 0.40 | 0.53 | 0.73 | 0.43 |
| | gbt_reg (scalars) | 0.22 | 0.34 | 0.44 | 0.63 | 0.29 |
| | random | 0.13 | 0.26 | 0.37 | 0.61 | 0 |
| | entropy | 0.10 | 0.20 | 0.29 | 0.49 | ~0.2 |
| | confidnet | 0.05 | 0.14 | 0.23 | 0.51 | -0.20 |
| oracle_ade (18.42 -> 20.73) | oracle | 0.55 | 0.81 | 0.99 | 1.21 | 1 |
| | gbt_reg_emb | 0.11 | 0.25 | 0.38 | 0.63 | 0.14 |
| | mlp_reg | 0.09 | 0.23 | 0.36 | 0.64 | 0.07 |
| | random | 0.14 | 0.28 | 0.40 | 0.64 | 0 |
| | entropy | 0.10 | 0.23 | 0.35 | 0.55 | ~0 |
| | confidnet | 0.13 | 0.28 | 0.46 | 0.68 | -0.18 |

Reading: in-domain the estimator clearly beats random/entropy (Spearman 0.44 >= 0.3 target) but keeps 53% of the gain
at 30%, under the 60% target; the oracle shows 86% is possible. Cross-dataset (ADE20K) it is at random level.
Embeddings carry most of the signal (pooled CLIP 49%, text 38%, scalars 13% of GBT importance), which explains the poor transfer.
Feature cost 2.3-2.5 ms/window on V100 (target ~0.3 ms); disagree_merged per-window loop is the main suspect.
Next: cut feature cost; try training on a COCO+ADE mix or dataset-agnostic features for transfer; then Phase 5.

### Phase 4 v2: feature cost (2026-12-02)

`estimator/features.py` vectorised (class max by scatter_reduce, one quantile call, text-similarity matrix
cached, exact 1/C class pruning for the bilinear argmax, batched window upsampling). Old code kept as
`estimator/features_ref.py`. Bench `estimator/bench_features.py` (jobs 26987499/500, V100, 100 images each,
results/phase4/bench/): all features identical to the reference (max |diff| 0 except txt_sim_* <= 4e-7 rounding).

| | COCO-Stuff (2.5 win/img) | ADE20K (8.4 win/img) |
|---|---|---|
| v1 features (ms/window) | 2.90 | 1.14 |
| v2, same features | 1.94 | 0.71 |
| v2 without disagree_merged (ms/window / ms/image) | 1.36 / 3.1 | 0.39 / 3.2 |
| cheap pipeline (ms/image) | 16.6 | 31.1 |
| refinement (ms/window) | 24.3 | 21.6 |

disagree_merged dropped: retraining the GBTs without it (results/phase4/models_nodis, `train.py --drop disagree_merged`)
gives the same ranking quality (gbt_reg_emb Spearman val 0.403 -> 0.403, oracle_coco 0.442 -> 0.443,
oracle_ade 0.140 -> 0.133). It is now 0 unless `merged=` is passed; run.py no longer passes it.
Remaining ~3 ms/image is fixed per-call overhead (about 150 kernel launches; GPU time ~0.5 ms), i.e. 1.6-5.6 %
of one window's refinement. Selected estimator: results/phase4/models_nodis/gbt_reg_emb.txt.

### Phase 4 v3: ADE20K transfer (2026-12-03)

`estimator/transfer_exp.py`, `estimator/transfer_curve.py` (Mac), results/phase4/transfer/. GBT huber on dcorrect,
no disagree_merged. ADE-trained variants use 5 folds by image over oracle_ade (always scored on unseen images).
Proxy (Spearman / share of gain at 30 %) on oracle_ade:

| training | rho / share@30% |
|---|---|
| COCO only: full / no text emb / no pooled / scalars / scalars+per-image z | 0.13/0.39, 0.14/0.40, 0.07/0.34, 0.02/0.29, 0.02/0.31 |
| ADE only, 100 / 200 / 400 / 800 images | 0.17/0.41, 0.26/0.49, 0.29/0.52, 0.32/0.56 |
| COCO + 800 ADE (weight 1 / 4 / 16) | 0.22/0.49, 0.28/0.54, 0.32/0.56 |

Real mIoU (job 26987605, `run.py --scores`, self_check ok, results/phase4/curves_ade_transfer), share of the
refine-all gain kept (none 18.42, all 20.73):

| selector | 10% | 20% | 30% | 50% |
|---|---|---|---|---|
| oracle | 0.55 | 0.81 | 0.99 | 1.21 |
| ADE only (800 img, out-of-fold) | 0.21 | 0.37 | 0.51 | 0.66 |
| COCO + ADE w4 | 0.17 | 0.30 | 0.40 | 0.67 |
| COCO only | 0.13 | 0.24 | 0.37 | 0.62 |
| random | 0.14 | 0.28 | 0.40 | 0.64 |
| entropy | 0.10 | 0.23 | 0.35 | 0.55 |

Reading: no feature change makes the COCO model transfer; labelled target-domain images do. With ~800 ADE images
the estimator beats random by +11 points of gain share at 30 % (real mIoU), and the learning curve is still rising.
So the estimator is per-dataset: GRACE needs a small labelled calibration set from the target domain (or more ADE
training images; raw ADE20K was deleted from $DATA to save space, re-download ~1 GB needed).
Also: bench job 26987499 shows FAILED only because Python segfaulted at exit after writing its results.

## Phase 5: gated pipeline, full val (2026-12-03)

Array job 26987756 (27 runs, all V100-PCIE-32GB, `GRACE_TIME=1`, `slurm/jobs/phase5_gated.txt`). Policies:
`grace:<est>:<b>` = MLP estimator (`estimator/export.py`, no disagree_merged), one global threshold at the
(1-b) quantile of its calibration scores; `gentropy` = same with cheap-pass entropy; `grandom` = Bernoulli(b).
Estimators: grace_coco.pt (trained estimator_train, calibrated estimator_val); grace_ade.pt (1,000 oracle_ade20k
train images, calibrated on 5-fold out-of-fold scores). Live policy scores match offline features (max diff 5e-4,
same decisions). none/all reproduce Phase 2 (COCO-Stuff 23.51/26.53, ADE20K 18.22/20.17).
Time = mean synced forward ms per image (first 5 images dropped), includes features + estimator.

| dataset | policy | rate | mIoU | share of gain | ms/img | vs all |
|---|---|---|---|---|---|---|
| COCO-Stuff | none / all | 0 / 1 | 23.51 / 26.53 | 0 / 1 | 14.6 / 78.5 | |
| COCO-Stuff | GRACE b=0.1 / 0.2 / 0.3 / 0.5 | 0.09 / 0.18 / 0.28 / 0.48 | 24.27 / 24.72 / 25.14 / 25.81 | 0.25 / 0.40 / 0.54 / 0.76 | 24.4 / 30.4 / 36.5 / 49.7 | 3.2x / 2.6x / 2.15x / 1.6x |
| COCO-Stuff | random b=0.2 / 0.3 / 0.5 | 0.20 / 0.29 / 0.50 | 24.33 / 24.66 / 25.29 | 0.27 / 0.38 / 0.59 | 30.0 / 36.6 / 49.8 | |
| COCO-Stuff | entropy b=0.2 / 0.3 / 0.5 | 0.19 / 0.28 / 0.47 | 23.90 / 24.14 / 24.72 | 0.13 / 0.21 / 0.40 | 27.9 / 33.7 / 45.8 | |
| ADE20K | none / all | 0 / 1 | 18.22 / 20.17 | 0 / 1 | 29.5 / 191.6 | |
| ADE20K | GRACE (ADE est.) b=0.1 / 0.2 / 0.3 / 0.5 | 0.09 / 0.18 / 0.27 / 0.46 | 18.66 / 18.94 / 19.20 / 19.58 | 0.23 / 0.37 / 0.50 / 0.70 | 48.6 / 63.7 / 79.8 / 110.7 | 3.9x / 3.0x / 2.4x / 1.7x |
| ADE20K | random b=0.2 / 0.3 / 0.5 | 0.20 / 0.30 / 0.50 | 18.80 / 19.07 / 19.55 | 0.30 / 0.44 / 0.68 | 68.2 / 84.4 / 115.8 | |
| ADE20K | entropy b=0.2 / 0.3 / 0.5 | 0.20 / 0.30 / 0.52 | 18.56 / 18.78 / 19.27 | 0.17 / 0.29 / 0.54 | 64.3 / 81.1 / 116.8 | |
| ADE20K | GRACE (COCO est.) b=0.2 / 0.3 / 0.5 | 0.001 / 0.004 / 0.03 | 18.22 / 18.23 / 18.28 | 0.00 / 0.01 / 0.03 | 32.6 / 33.6 / 38.4 | |

Reading:
- The offline Phase 4 curves hold end to end: COCO-Stuff GRACE keeps 54% of the gain at 28% of windows (Phase 4
  predicted 53% at 30%); ADE20K 50% at 27% (Phase 4: 51%).
- At equal time GRACE is above random and entropy on both sets (figures). Gate overhead is negligible: GRACE and
  random cost the same ms at the same refine rate.
- Realised refine rate is a little below the budget (0.28 for b=0.3): val scores sit slightly lower than the
  calibration set. Fine for a budget, but a per-image top-k policy would hit it exactly.
- The COCO estimator's global threshold is far too high for ADE20K, so it barely refines (consistent with Phase 4:
  the estimator is per-dataset and its calibration too).
- ADE20K margin over random is small (+6 points at 30%); more ADE training images is the lever (curve still rising).
- Median ms is step-shaped (windows refined in batches of 32), so use the mean.
Files: results/phase5/summary.{csv,md}, results/phase5/runs/*/*/metrics.json, analysis/phase5_plots.py.

## Phase 5b: data scale-up, model search, final estimators (2026-12-03/04)

Data (gain logs + features, same code as Phase 3/4, labels from refining each window alone):
- ADE20K: all remaining train images, 9,000 (`splits/ade20k_extra.txt`, job 26994480 pack + phase3_oracle array)
  and 10,210 (`splits/ade20k_extra2.txt`), 19,210 in total, 143k windows. `oracle_ade20k` (1,000) stays held out.
  Fixed along the way: no `unzip` on compute nodes (use Python zipfile); `phase3_oracle.sbatch` takes
  `TAR_OVERRIDE` and an `IDX` placeholder for array shards.
- COCO-Stuff: all remaining train images with annotations, 97,287 (`splits/coco_extra.txt`,
  `slurm/phase5_coco_extra.sbatch`, 10 shards x ~35 min; train2017.zip + stuffthingmaps downloaded to node scratch,
  labels converted with MMSeg's clsID_to_trID table; 20 est_val labels checked bit-identical to Phase 1).
  Total 116,287 images / 298,488 windows.

Learning curves (share of gain at 30% of windows, held-out 1,000 oracle images, `results/phase5/{coco_curve,ade_extra}.json`):
- COCO-Stuff MLP/GBT: 1k 0.45/0.47, 5k 0.50/0.54, 19k 0.57/0.585, 116k 0.596/0.603. Flattening.
- ADE20K MLP/GBT: 1k 0.53/0.58, 5k 0.63/0.67, 19.2k 0.66/0.69. Large gain from more ADE labels.

Model search (`estimator/model_search.py`, results/phase5/search_*.json): MLP, wide, deep, strong reg., rank loss,
GBT, 5-seed MLP ensemble, 5-seed wide ensemble, GBT+ensemble blend. Seed ensembles beat every single model; the
blend is only marginally better on ADE20K and needs LightGBM on CCR, so the deployed estimators are ensembles:
- `grace_coco_all.pt`: 5 x MLP(512,128, dropout 0.3), all 116k images; test Spearman 0.51, share@0.3 0.62.
- `grace_ade_all.pt`: 5 x MLP(256,64, dropout 0.2), all 19.2k images; test Spearman 0.47, share@0.3 0.70.
  Calibrated on oracle_ade (the only held-out ADE labels), so its full-val threshold is not tuned on val.
`grace/policies.py` loads v1 (single net) and v2 (ensemble, mean of z-scored outputs). Live-vs-offline checks:
ADE job 26995599 (258 windows, max diff 0.0017, Spearman 1.0), COCO job 26996066 (72 windows, max diff 0.0012,
Spearman 1.0, same decisions).

Full val, V100 (jobs 26995xxx ADE, 26996067 COCO; `slurm/jobs/phase5b_gated.txt`; results/phase5/runs_b):

| dataset | GRACE final b | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 |
|---|---|---|---|---|---|---|---|
| COCO-Stuff | share of gain | 0.18 | 0.32 | 0.47 | 0.61 | 0.80 | 0.95 |
| COCO-Stuff | mIoU / ms | 24.06 / 22.0 | 24.47 / 26.4 | 24.94 / 32.4 | 25.34 / 38.4 | 25.93 / 50.5 | 26.37 / 63.7 |
| ADE20K | share of gain | 0.21 | 0.34 | 0.53 | 0.67 | 0.87 | 0.99 |
| ADE20K | mIoU / ms | 18.63 / 45.0 | 18.88 / 54.2 | 19.26 / 70.2 | 19.53 / 85.5 | 19.92 / 117.9 | 20.15 / 148.8 |

At 30%: COCO-Stuff 0.61 (v1 0.54, random 0.38, entropy 0.21), 2.05x faster than refine-all; ADE20K 0.67 (v1 0.50,
random 0.44, entropy 0.29), 2.24x faster. At 70% both essentially match refine-all at 1.2-1.3x the speed.
Report: `docs/Phase0-5_Progress_Report.pdf` (`python analysis/phase5_plots.py && python docs/report/build_phase0-5.py`).

## Phase 6: label-free generalisation, cheaper refiners, cascade (2026-12-04)

Goal: GRACE on datasets whose images and labels the estimator never saw, and against the strongest uniform baselines.

Val gain logs (`slurm/phase6_val_log.sbatch`, `gain_logging/run.py --val`): all 8 benchmarks' full val sets
(`splits/val_<ds>.txt`), `results/phase6/val_<ds>_<i>` (windows.csv / emb.npy stay out of git).

Leave-one-domain-out (domains voc | context | coco | ade | city; datasets sharing images held out together):
`estimator/lodo.py` (MLP proxy study, `slurm/phase6_lodo.sbatch`, `results/phase6/lodo_mlp_*.json`) and
`estimator/lodo_export.py` (5 x MLP(512,128) ensembles on the other domains' val logs + the COCO/ADE train logs,
`slurm/phase6_lodo_export.sbatch`). Calibration is transductive but label-free: z-scores and global thresholds from
the target's unlabelled val windows. Exported as `grace_lodo_<ds>.pt` (policy `grace:lodo_<ds>:<b>`).

Full val, V100 (`slurm/jobs/phase6_gated.txt`, 112 runs, array 27005536; results/phase6/runs/gated). Share of the
refine-all mIoU gain at 30 % of windows (real mIoU, not proxy):

| | voc21 | voc20 | ctx60 | ctx59 | coco_stuff | coco_obj | ade20k | city | mean |
|---|---|---|---|---|---|---|---|---|---|
| GRACE (label-free) | 0.70 | 0.72 | 0.51 | 0.49 | 0.40 | 0.49 | 0.43 | 0.48 | 0.53 |
| entropy | 0.36 | 0.12 | 0.27 | 0.31 | 0.23 | 0.29 | 0.29 | 0.53 | 0.30 |
| random | 0.35 | 0.40 | 0.35 | 0.36 | 0.38 | 0.38 | 0.44 | 0.39 | 0.38 |

Uniform cheaper refiners (`--vfm-arch`, `--slide-stride`; `slurm/jobs/phase6_cheap.txt`, 20 runs, array 27007020;
DINO S/16, S/8, B/16 weights from the official hub URLs in $PROJ/cache/torch/hub). They dominate gating B/8:
COCO-Stuff B/16-all 25.70 mIoU at 27.0 ms vs GRACE-gated B/8 at 30 % 24.72 at 39.6 ms (B/8-all 26.53 / 78.6 ms).
B/8 with stride 224 nearly matches stride 112 (COCO-Stuff 26.49 at 66.1 ms, VOC21 61.22 at 65.0 ms).

Cascade (`--cascade-arch dino_vitb16`, `grace/pipeline.py` `vfm_low`): B/16 refines every window, B/8 re-refines
the policy's top fraction. `slurm/jobs/phase6_cascade.txt` (164 runs, array 27012412: cascade with GRACE / entropy /
random, B/16-only gating, B/16-all for the remaining 4 datasets).
The B/8-over-cheap estimators rank B/8-over-B/16 gains poorly, so new targets were logged:
`gain_logging/run.py --base-arch dino_vitb16` (`slurm/phase6_b16_log.sbatch`, all 8 val sets + 19k COCO-Stuff train
+ 9k ADE20K train, arrays 27012846-55, 34 tasks, 2-15 min each), LODO ensembles retrained
(`lodo_export.py --tag b16`, array 27012856 -> `grace_lodo16_<ds>.pt`) and the cascade rerun
(`slurm/jobs/phase6_cascade16.txt`, 32 runs, array 27012857). Watcher bug fixed on the way (remote `grep` exit code
made every check look like a dropped connection).

Share of the B/16-all -> B/8-all gap at 30 % of windows (results/phase6/summary.json):

| | voc21 | voc20 | ctx60 | ctx59 | coco_stuff | coco_obj | ade20k | city | mean |
|---|---|---|---|---|---|---|---|---|---|
| GRACE, B/16 target | 0.63 | 0.79 | 0.50 | 0.49 | 0.45 | 0.43 | 0.36 | 0.48 | 0.52 |
| GRACE, B/8 target | 0.40 | 0.74 | 0.41 | 0.40 | 0.45 | 0.40 | 0.38 | 0.44 | 0.45 |
| entropy | 0.24 | 0.40 | 0.24 | 0.34 | 0.25 | 0.30 | 0.34 | 0.49 | 0.33 |
| random | 0.33 | 0.32 | 0.40 | 0.37 | 0.37 | 0.34 | 0.35 | 0.39 | 0.36 |

Pareto (`analysis/figures/phase6_pareto.png`): the retrained GRACE cascade is the best curve between B/16-all and
B/8-all on 7/8 datasets (Cityscapes: entropy as good). But the B/16 -> B/8 gap is only 0.6-2.1 mIoU, so gains are a
few tenths of mIoU, and uniform B/8 at stride 224/336 lies above the cascade where it was run (VOC21, Context60,
COCO-Stuff, ADE20K). B/16 gated by GRACE gives the best low-cost points (VOC21 57.8 mIoU at 18.9 ms vs 54.7 / 12.7).
Next: cascade at stride 224, stride baselines on all 8 sets, non-transductive calibration.
Figures/tables: `python analysis/phase6_plots.py` -> results/phase6/summary.{csv,json},
analysis/figures/phase6_{pareto,share}.png.

### Phase 6b: cascade at stride 224 (2026-12-05)

`slurm/jobs/phase6_s224.txt` (79 runs; test array 27014012 on 20 images, full array 27014013, all COMPLETED):
for all 8 sets, B/16-all and the GRACE (lodo16) / random cascade at 10/20/30/50 % with `--slide-stride 224`,
plus uniform B/8 at stride 224/336 for VOC20, Context59, COCO-Object, Cityscapes (Cityscapes 224 only: crop is 224).
Thresholds were calibrated on stride-112 windows. The realised refine rate stays within ±0.02 of the budget,
except Cityscapes (0.06 / 0.18 / 0.32 / 0.63).

Share of the stride-224 gap (B/16-all s224 -> B/8-all s224) at 30 %:

| | voc21 | voc20 | ctx60 | ctx59 | coco_stuff | coco_obj | ade20k | city | mean |
|---|---|---|---|---|---|---|---|---|---|
| GRACE cascade | 0.62 | 0.78 | 0.48 | 0.47 | 0.43 | 0.41 | 0.37 | 0.37 | 0.49 |
| random cascade | 0.34 | 0.48 | 0.35 | 0.34 | 0.35 | 0.34 | 0.33 | 0.31 | 0.36 |

Examples (mIoU / ms): VOC21 B/16 s224 59.30 / 23.7, GRACE 30 % 60.49 / 41.5, 50 % 60.89 / 50.3,
uniform B/8 s224 61.22 / 65.0. COCO-Stuff 25.65 / 24.2 -> 26.01 / 44.1 -> 26.49 / 66.1.
Uniform B/8 at stride 224 no longer dominates the cascade: the stride-224 GRACE cascade is on the Pareto front for
4/4 budgets on VOC21, Context59, COCO-Object and 3/4 on VOC20, Context60, COCO-Stuff, 2/4 on ADE20K. It fills the
range between B/16 (about 24 ms) and B/8 (about 65 ms), but the mIoU spread there is only 0.6-1.9.
Cityscapes is the exception: stride 224 costs 2.2 mIoU for B/16 (33.85 vs 36.0), so stride-112 runs dominate it.
The stride-112 cascade is now on the front 4/4 on six sets, 2/4 on ADE20K and 1/4 on Cityscapes.

### Phase 6c: non-transductive calibration (2026-12-05)

Until now each target's thresholds and member z-scores came from its own unlabelled val windows (transductive).
`estimator/recalibrate_source.py` (`slurm/phase6_recalib.sbatch`, array 27022274) keeps the trained members and
recalibrates them on source val windows only (`grace_lodo[16]src_<ds>.pt`). The source thresholds do not transfer:
the realised rate at a nominal 30 % ranges from 0.04 (ADE20K) to 0.42 (Context) for GRACE, and from 0 to 0.97 for
entropy (`results/phase6/estimators/lodo[16]src_*.json`). Score distributions shift between datasets.
So two policies that never use a target window before it arrives were added to `grace/policies.py`:
- `gonline:<est>:<b>`: the threshold is the (1-b) quantile of the scores of the test windows seen so far (last
  20000; the source threshold is used for the first 200 windows).
- `gtopk:<est>:<b>`: refine the top share b of each image's windows.

Baseline: per-image top-k entropy (`entropy:<b>`). Grid `slurm/jobs/phase6_srccal.txt`, 192 runs (test 27022275,
full 27022276, all COMPLETED), gate B/8 and cascade B/16->B/8, 8 sets x 4 budgets.

Share of the gain at an equal realised refine rate of 30 % (interpolated; per-image top-k rounds up to about 0.42 at
b = 0.3). Script: `analysis/phase6c_share.py` -> `results/phase6/share_at_rate0.3.json`, `analysis/figures/phase6c_share.png`.

| gate B/8 | voc21 | voc20 | ctx60 | ctx59 | coco_stuff | coco_obj | ade20k | city | mean |
|---|---|---|---|---|---|---|---|---|---|
| GRACE transductive | 0.70 | 0.72 | 0.51 | 0.49 | 0.40 | 0.49 | 0.43 | 0.48 | 0.526 |
| GRACE online | 0.70 | 0.72 | 0.50 | 0.49 | 0.41 | 0.48 | 0.44 | 0.48 | 0.527 |
| GRACE per-image | 0.50 | 0.60 | 0.45 | 0.48 | 0.49 | 0.45 | 0.48 | 0.45 | 0.488 |
| entropy per-image | 0.42 | 0.51 | 0.42 | 0.46 | 0.46 | 0.41 | 0.45 | 0.52 | 0.456 |
| entropy global (transd.) | 0.36 | 0.12 | 0.27 | 0.31 | 0.23 | 0.29 | 0.29 | 0.53 | 0.300 |
| random | 0.35 | 0.40 | 0.36 | 0.36 | 0.39 | 0.39 | 0.44 | 0.39 | 0.384 |

| cascade | voc21 | voc20 | ctx60 | ctx59 | coco_stuff | coco_obj | ade20k | city | mean |
|---|---|---|---|---|---|---|---|---|---|
| GRACE transductive | 0.63 | 0.79 | 0.49 | 0.49 | 0.45 | 0.43 | 0.36 | 0.48 | 0.515 |
| GRACE online | 0.62 | 0.78 | 0.50 | 0.49 | 0.45 | 0.43 | 0.38 | 0.47 | 0.515 |
| GRACE per-image | 0.47 | 0.65 | 0.44 | 0.45 | 0.48 | 0.47 | 0.39 | 0.46 | 0.477 |
| entropy per-image | 0.42 | 0.58 | 0.42 | 0.43 | 0.47 | 0.44 | 0.39 | 0.54 | 0.463 |
| entropy global (transd.) | 0.24 | 0.40 | 0.24 | 0.34 | 0.25 | 0.30 | 0.34 | 0.49 | 0.326 |
| random | 0.33 | 0.32 | 0.40 | 0.38 | 0.38 | 0.35 | 0.35 | 0.40 | 0.363 |

Findings:
- The online threshold matches transductive calibration (gate 0.527 vs 0.526, cascade 0.515 vs 0.515). Its realised
  rate at b = 0.3 is 0.25-0.34, so the label-free result no longer needs a pre-pass over the target set.
- Per-image entropy is a much stronger baseline than global entropy (0.46 vs 0.30), and the gap to GRACE shrinks
  from about 0.22 to about 0.06.
- GRACE online beats per-image entropy by a wide margin on VOC and Context. It is about equal or slightly worse on
  COCO-Stuff, ADE20K, COCO-Object (cascade) and Cityscapes. The mean advantage is driven by VOC/Context.
- Ranking across images helps GRACE (online > per-image top-k on 6/8 sets) but not entropy.

### Phase 6d: confidence intervals, Boundary IoU, FLOPs (2026-12-05/06)

`eval/run_eval.py --perimage` (`grace/metrics.py` GraceIoUMetric) saves each image's per-class areas and Boundary IoU
(Cheng et al. 2021, d = 2 % of the image diagonal). mIoU recomputed from the saved areas equals mmseg's on every set.
Grid `slurm/jobs/phase6_ci.txt` (216 runs, test 27032220, full 27032221, all COMPLETED): none, B/8-all, B/16-all and,
at 10/20/30/50 %, GRACE online / per-image entropy / random for gate and cascade.
Per-image files stay on CCR (outputs/phase6_ci, also copied to results/phase6/runs/ci locally; git-ignored, 138 MB).
`analysis/phase6d_ci.py`: 2000 paired bootstrap resamples of images per dataset -> results/phase6/ci_summary.json,
analysis/figures/phase6d_ci.png. Gain share at an equal realised rate of 30 %, 95 % CI:

| mean over 8 sets | gate B/8 | cascade |
|---|---|---|
| GRACE online | 0.527 [0.506, 0.547] | 0.514 [0.483, 0.562] |
| entropy per-image | 0.455 [0.443, 0.468] | 0.464 [0.446, 0.487] |
| random | 0.384 [0.368, 0.400] | 0.363 [0.338, 0.390] |
| GRACE - entropy per-image | +0.071 [0.049, 0.092], p < 0.001 | +0.051 [0.019, 0.089], p < 0.001 |
| GRACE - random | +0.142 [0.119, 0.166], p < 0.001 | +0.151 [0.112, 0.206], p < 0.001 |

Per dataset, GRACE online vs per-image entropy (gate / cascade): significantly better on VOC21, VOC20, Context60,
Context59 (cascade; gate CI touches 0); COCO-Object gate better, cascade tie; ADE20K tie; COCO-Stuff gate worse
(-0.054 [-0.091, -0.020]), cascade tie; Cityscapes gate tie, cascade worse (-0.066 [-0.110, -0.020]).
The CIs cover image sampling only; the choice of the 8 datasets is fixed.

Boundary IoU: refinement helps boundaries more than area (VOC21 bIoU 25.6 cheap -> 34.8 B/8-all, mIoU 54.7 -> 61.2).
Boundary gain share at 30 %: gate GRACE 0.41 [0.40, 0.42], entropy per-image 0.35, random 0.30;
cascade 0.41 / 0.36 / 0.32.

FLOPs (`slurm/jobs/phase6_flops.txt`, 40 runs, array 27032230, GRACE_FLOPS=1, first 50 images; matmul + conv,
FLOPs = 2 x MACs; `analysis/phase6d_flops.py` -> results/phase6/flops.json). Cost is linear in the refine rate.
GFLOPs per image, VOC21: cheap head 199, B/16-all 412, B/8-all 1278, gate at 30 % 523 (0.41 of B/8-all),
cascade at 30 % 672 (0.53). ADE20K: 620 / 1281 / 3979 / 1627 / 2090. One FLOPs task (27032230_38) segfaulted at
interpreter exit after writing its metrics.

## Phase 6e: CLIP-DINOiser external baseline (2026-12-07)

CLIP-DINOiser (Wysoczanska et al., ECCV 2024; repo a954aae, checkpoint last.pt, OpenCLIP ViT-B-16 laion2b_s34b_b88k)
ported to MMSeg 1.x as `grace/clip_dinoiser_seg.py` (`eval/run_eval.py --method clipdinoiser`). Its own packages live in
$PROJ/envs/dinoiser_site (grace env untouched). Own protocol: short side 448, slide 448 / stride 224, FOUND background
filter on VOC21 and COCO-Object. Jobs: `slurm/jobs/phase6_dinoiser.txt` (array 27053279, full val, --perimage,
V100) and `slurm/jobs/phase6_dinoiser_flops.txt` (array 27053280, GRACE_FLOPS=1, first 50 images).
`analysis/phase6e_dinoiser.py` -> results/phase6/dinoiser.json, analysis/figures/phase6e_dinoiser.png; paired image
bootstrap (2000) of GRACE minus CLIP-DINOiser mIoU (same images, same order).

Reproduction (mIoU, ours / paper): VOC21 61.6 / 62.1, VOC20 80.6 / 80.9, Context60 33.7 / 32.4, Context59 35.8 / 35.9,
COCO-Stuff 24.6 / 24.6, COCO-Object 34.6 / 34.8, ADE20K 20.1 / 20.0, Cityscapes 31.1 / 31.7. CLIP-DINOiser costs
387-398 GFLOPs per image (349 ADE20K, 523 Cityscapes), 48 ms median on a V100 for VOC21.

| mIoU (GFLOPs) | CLIP-DINOiser | uniform B/16 | gate @30% | cascade @30% | uniform B/8 |
|---|---|---|---|---|---|
| VOC21 | **61.6** (397) | 59.3 (412) | 59.3 (523) | 60.6 (672) | 61.2 (1278) |
| VOC20 | **80.6** (397) | 79.7 | 79.4 | 80.2 | 80.3 |
| Context60 | 33.7 (387) | 35.8 (389) | 34.7 | 36.2 | **36.7** |
| Context59 | 35.8 | 38.2 | 37.6 | 38.7 | **39.3** |
| COCO-Stuff | 24.6 | 25.7 | 24.7 | 26.1 | **26.5** |
| COCO-Object | 34.6 | 36.3 | 34.8 | 36.8 | **37.5** |
| ADE20K | 20.1 (349) | 19.4 (1281) | 19.2 | 19.7 | **20.2** (3979) |
| Cityscapes | 31.1 (523) | 36.0 (1450) | 35.4 | 37.0 | **38.1** (4057) |
| mean | 40.3 | 41.3 | 40.6 | 41.9 | 42.5 |

Paired CIs (GRACE cascade @30% minus CLIP-DINOiser): VOC21 -1.0 [-2.5, +0.5], VOC20 -0.4 [-1.9, +1.2] (ties);
Context60 +2.6, Context59 +2.9, COCO-Stuff +1.5, COCO-Object +2.2, Cityscapes +5.8 (all CIs above 0); ADE20K -0.4
[-1.1, +0.4] (tie). Gate @30% vs CLIP-DINOiser: worse on VOC21 (-2.3) and ADE20K (-0.9), tie on VOC20, COCO-Stuff,
COCO-Object, better on Context and Cityscapes. CLIP-DINOiser is cheaper: at about 390 GFLOPs it sits between the
cheap head and the GRACE points on the 448-short-side sets. On ADE20K and Cityscapes the GRACE protocol uses larger
inputs, so FLOPs there are not like for like. At about equal FLOPs, uniform B/16 (training-free) beats CLIP-DINOiser on
Context60, Context59, COCO-Stuff and COCO-Object (+1.1 to +2.4); CLIP-DINOiser wins VOC21 (+2.3) and ties VOC20, which is
largely its FOUND background filter.

## Thesis ablations, consolidated (2026-12-19)

`analysis/ablations.py` -> results/ablations.{json,md}. Collects the ablations run in Phases 4-6 into six tables
(training target and loss, feature groups, model family and ensembles, training-set size, decision unit, calibration
and budget policy). No training or GPU: everything is read from existing results, except the decision-unit study,
which is new and reuses saved window scores on the held-out oracle sets.

Decision unit (proxy share of gain at an equal share of windows refined, 30 %):

| | window, estimator | whole image, estimator | window, oracle | whole image, oracle |
|---|---|---|---|---|
| oracle_coco (2.5 windows/image) | 0.585 | 0.592 | 0.863 | 0.816 |
| oracle_ade (8.4 windows/image, out-of-fold ADE estimator) | 0.556 | 0.542 | 1.103 | 0.873 |

Reading: with today's estimator, window-level and whole-image decisions keep about the same share; the oracle shows
that window-level decisions have much more room (ADE20K 1.10 vs 0.87), so the headroom left is in ranking windows
within an image, where the estimator is weakest. Still open for the thesis: qualitative figures and the SAM refiner
study (both need CCR GPU runs).

## Thesis qualitative figures (2026-12-19)

`GRACE_DUMP=<dir>` in grace/segmentor.py: per image, also runs refine-none and refine-all and saves the three label maps,
ground truth, window boxes, decisions and scores (off unless set; normal runs unchanged). Job
`slurm/thesis_qualitative.sbatch` + `slurm/jobs/thesis_qualitative.txt` (array 27261794, debug test 27261790 on an A40,
all COMPLETED, 1-2 min each): GRACE online gate at 30 % (`gonline:lodosrc_<ds>:0.3`), first 120 val images of VOC21,
Context59, COCO-Stuff, ADE20K and 60 of Cityscapes; dumps in $PROJ/outputs/thesis_qual (18 MB). Realised rate 0.29.
Because only the first images are run, the online threshold sees fewer past windows than in the full-val runs; the
figures are illustrations, not results. `analysis/qualitative.py` picks images by pixel accuracy and draws
analysis/figures/thesis_qualitative_{success,skip,failure}.png (summary results/thesis_qualitative.json); the RGB files
were extracted from the packed tars for the 12 picked images only.
Reading: successes are refinements of cluttered regions and object boundaries; the clearest failures are whole images
where every window scores below the threshold (0 of 3-8 windows refined) although refine-all helps a lot, e.g. water
vs grass texture on Context59 and large COCO-Stuff stuff regions.

## Thesis SAM study: image-level GRACE gate for Trident's SAM refinement (2026-12-19)

Downloads (approved): SAM ViT-B checkpoint sam_vit_b_01ec64.pth (375 MB, dl.fbaipublicfiles.com, md5 prefix 01ec64
matches) -> $PROJ/cache/sam/; segment-anything 1.0 (pip --target, --no-deps) -> $PROJ/envs/sam_site (grace env untouched).
`grace/sam_refine.py`: Trident's sam_refinement and helpers (seg_utils/utils.py, Apache-2.0, attributed), SAM ViT-B fp16
with fp32 prompt encoder / mask decoder, Trident config (coarse_thresh 0.2, minimal_area 225, sam_mask_coff 0.005,
sam_iou_thresh 0.80); encoder input cast to fp16 in our own set_image. Trident refines whole images, so the gate is
per image. `eval/run_eval.py --sam-study <est>` (with --refine none): per image, class areas of the cheap head and of
cheap + SAM, GRACE score = mean of the label-free LODO estimator's window scores (lodosrc_<ds>, trained on DINO gains
only), mean window entropy, SAM ms. Debug 27261812 (A40, 5 images); full array 27261814 (8 sets, all COMPLETED, 5-20 min
each). `analysis/sam_gate.py` -> results/thesis_sam.json, analysis/figures/thesis_sam_gate.png (1,000 paired bootstrap).

Share of the SAM gain at 30 % of images: GRACE 0.435, entropy 0.203, random 0.297, oracle 0.842 (mean of 8).
GRACE > random on 7/8 (CIs above 0; COCO-Stuff tie), > entropy on 8/8. Cheap + SAM mIoU: VOC21 54.7 -> 63.4 (above
ProxyCLIP 61.2), COCO-Stuff 23.5 -> 24.8, ADE20K 18.2 -> 18.8, Cityscapes 33.5 -> 38.8. SAM 120-176 ms per image
(850 ms on Cityscapes, 2048x1024). Caveat: Trident's SAM step on GRACE's cheap head, not the full Trident model.

Project guide for the thesis: docs/GRACE_Project_Guide.pdf (17 pages, source docs/report/GRACE_Project_Guide.html).

## Hybrid selector: tested, not adopted (2026-12-25)

`analysis/hybrid_select.py` -> results/hybrid_select.json. Score z(g) - lam * image mean + w * within-image entropy rank,
settings chosen on held-out train images only (oracle_coco, oracle_ade; saved gbt_reg_emb scores). The idea was motivated
by the Phase 6 val results, so it is a follow-up, not a pre-planned experiment. Rule fixed before looking: adopt only if
the paired bootstrap CI of hybrid - GRACE is above 0. Pixel-gain share at 30 %: COCO 0.585 -> 0.592 (CI -0.008..+0.018),
COCO -> ADE20K shift 0.387 -> 0.398 (CI -0.001..+0.021) for lam 0, w 0.25. Not adopted; lam > 0 does not help on either set.
A hard one-window-per-image minimum was not run: at 2.5 windows per image it needs about 40 % of COCO-Stuff windows.
Limits: pixel proxy, not mIoU; GBT scores, not the deployed LODO ensembles.

Diagnostic (`analysis/proxy_vs_miou.py`, results/proxy_vs_miou.json): per-image entropy keeps 0.343 of the dcorrect gain
but 0.456 of the mIoU gain (mean of 8; higher in mIoU on all 8). Random also exceeds its rate in mIoU (0.384 at 30 %), so
only part of the gap is specific to entropy. Hypothesis: a class-balanced (linearised mIoU) target would help. Needs per-class
areas per window, which were not logged, so gain logging and training must be rerun on CCR (unreachable today, VPN).

## Phase 7 follow-up: class-balanced (mIoU) target, adopted for the gate (2026-12-25)

Motivated by results/proxy_vs_miou.json (benchmark results), so a follow-up, not a pre-planned experiment.
`gain_logging/run.py --class-deltas`: per window dI, dP per class, per image class areas (no / all windows refined). Debug 27335604
(2 x 20 images: sum dI = dcorrect exactly, correlation with the old logs > 0.999), full array 27335779 (31 tasks, all
COMPLETED) -> $PROJ/results/phase7/<log>/class_deltas.npz (69 MB). Target = first-order mIoU change on the source dataset
(`estimator/class_target.py`; checked against exact finite differences on synthetic data, max error 0.03 %).

Held-out test on train images (27335780 / 27335781, results/phase7/dev.json; rule fixed first: go only if the mean paired CI > 0).
Share at 30 %, pixel -> class-balanced: COCO->COCO 0.641 -> 0.808, ADE->ADE 0.757 -> 1.083, COCO->ADE 0.386 -> 0.693,
ADE->COCO 0.398 -> 0.461 (CI includes 0). Mean +0.216 [0.142, 0.269]; blend of both targets +0.104. GO with class-balanced.
Offline additive mIoU overstates gains with overlapping windows (refine-all scores 1.38 / 1.71 instead of 1).

Benchmarks: LODO export + source calibration 27336491 (`lodo_export.py --class-logs`, estimators grace_lodocb[src]_<ds>.pt
in $PROJ/results/phase7/estimators; COCO windows sampled from est_train + oracle_coco only), 32 real runs 27336492
(slurm/jobs/phase7_cb.txt), `analysis/phase7_cb.py` -> results/phase7/cb_summary.json. Rule: adopt if mean paired CI > 0.
Gain share at 30 % (voc21 voc20 ctx60 ctx59 stuff object ade city | mean):
class-balanced 0.718 0.787 0.553 0.523 0.475 0.601 0.554 0.434 | 0.581;  pixel 0.696 0.726 0.500 0.492 0.404 0.481 0.437 0.476 | 0.527
class-balanced - pixel +0.054 [0.036, 0.072]; - per-image entropy +0.125 [0.103, 0.146] (6 wins, COCO-Stuff tie, Cityscapes loss).
ADOPTED for the gate. Not redone with this target: cascade, SAM study, CLIP-DINOiser comparison, timing/FLOPs (same network size).
