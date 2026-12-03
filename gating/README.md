# gating/ (Phase 5)

Base pass on all windows -> estimator -> select (top-k% budget or gain > tau) ->
one batched refinement call -> merge refined and unrefined logits (watch for seams in overlaps).
Must reproduce ProxyCLIP with an all-true mask and the CLIP-only result with an all-false mask.
