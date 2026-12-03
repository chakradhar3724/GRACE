"""Window-selection policies. Each sees only the cheap outputs and returns a (N,) bool mask.

Spec strings (used in configs and on the command line):
  all | none | random:<frac> | entropy:<frac> | margin:<frac>
<frac> is the share of an image's windows to refine (rounded up, at least 1 if frac > 0).
The learned GRACE estimator is added in Phase 4/5 with the same interface.
"""
import math

import torch


def _topk_mask(score, frac):
    n = score.numel()
    k = min(n, math.ceil(frac * n)) if frac > 0 else 0
    mask = torch.zeros(n, dtype=torch.bool, device=score.device)
    if k:
        mask[score.topk(k).indices] = True
    return mask


def window_entropy(base_logits, logit_scale=40.0):
    p = (base_logits.float() * logit_scale).softmax(1)
    return -(p * p.clamp_min(1e-12).log()).sum(1).mean((1, 2))


def window_low_margin(base_logits, logit_scale=40.0):
    p = (base_logits.float() * logit_scale).softmax(1)
    top2 = p.topk(2, dim=1).values
    return -(top2[:, 0] - top2[:, 1]).mean((1, 2))   # higher = less confident


def make_policy(spec, logit_scale=40.0, seed=0):
    if spec in (True, "all"):
        return True
    if spec in (False, None, "none"):
        return False
    name, frac = spec.split(":")
    frac = float(frac)
    if name == "random":
        gen = torch.Generator().manual_seed(seed)
        return lambda base_logits, boxes: _topk_mask(torch.rand(len(boxes), generator=gen), frac)
    if name == "entropy":
        return lambda base_logits, boxes: _topk_mask(window_entropy(base_logits, logit_scale), frac)
    if name == "margin":
        return lambda base_logits, boxes: _topk_mask(window_low_margin(base_logits, logit_scale), frac)
    raise ValueError(f"unknown refine policy {spec!r}")
