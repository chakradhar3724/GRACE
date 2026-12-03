# Proposal review notes (to address before or during the project)

## Technical
1. **Per-window gain target.** mIoU is a dataset-level metric and does not split into windows.
   Use correct-pixel change (simple) or each window's change in intersection/union counts
   (linearised mIoU change). State the choice; it is what the estimator learns.
2. **Shared computation.** NACLIP/SCLIP and ProxyCLIP share CLIP layers 1..L-1. Refining a
   window should cost only the DINO pass + an alternative last layer. Don't run two full pipelines.
3. **Window count caps savings.** VOC images give ~2–3 windows at short side 336, stride 112.
   Gating matters most on Cityscapes and ADE20K. Add whole-image gating as a baseline; report per dataset.
4. **FLOPs ≠ latency.** Batch selected windows dynamically; count estimator and feature cost.
5. **Seams.** Overlapping windows are averaged; mixing refined and unrefined neighbours can leave seams.
   Describe the merge and check it with boundary IoU.
6. **Negative gain.** If refinement hurts some windows, a gain-trained selector can beat always-refine.
   Measure how often in the oracle study.
7. **"Training-free" framing.** The gate is trained on COCO-Stuff (train only). Present it as a
   training-free segmenter plus a small learned gate; compare fairly with CLIP-DINOiser.
8. **Class-agnostic claim.** Pooled CLIP features may carry class semantics: ablate them; test on Cityscapes.

## Evaluation
- Main result: mIoU vs GFLOPs curve over 10–100% budgets with area under the curve.
- Ranking: Spearman(predicted, true gain); share of oracle gain captured at top-k%.
- Extra baselines: ConfidNet-style "predict base error" selector; cost-matched DINOv2 ViT-S always-refine.
- Name all eight benchmarks: VOC-21, VOC-20, Context-60, Context-59, COCO-Stuff, COCO-Object, ADE20K, Cityscapes.
- Target, e.g. ≥95% of ProxyCLIP's gain at ≤40% of windows refined; hypotheses H1 (gain concentrated),
  H2 (gain predictable), H3 (gain-trained beats confidence under shift).

## Literature and writing
- Discuss PointRend [11] and MagNet [12]: closest "refine only where needed" prior work.
- Refs 7, 10, 17, 18, 20, 22, 23 are listed but not discussed: discuss or remove. Shorten HOPS / DR-Seg.
- Add numbered in-text citations.
- Verify: 44 → 81 GFLOPs, 40.3 → 44.4 and 44.4 → 48.6 mIoU, and the 2026 arXiv IDs.
- Use the name GRACE throughout; end the introduction with a contributions list.

## Phase 1 decisions (applied in the execution plan)
- Oracle study uses **train** images (COCO-Stuff, ADE20K) so val sets stay zero-shot.
- Estimator uses a 20k COCO-Stuff train subset, split 95/5 by image, disjoint from oracle images.
- COCO-Stuff needs label conversion (182 → 171); COCO-Object is built after it.
- Likely two model environments (MMSeg 1.x and 0.x) plus `grace-prep`.
