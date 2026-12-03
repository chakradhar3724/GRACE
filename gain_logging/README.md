# gain_logging/ (Phase 3)

`run.py`: for each window save compressed base logits, refined prediction, ground truth and
per-window scores for base and refined. Target: `g(w) = score_refined(w) - score_base(w)`.
Decide and document the score: correct-pixel count, or the window's contribution to the
dataset-level intersection/union counts (closer to mIoU). One output file per shard.
