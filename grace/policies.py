"""Window-selection policies. Each sees only the cheap outputs and returns a (N,) bool mask.

Spec strings (used in configs and on the command line):
  all | none                       refine every / no window
  random:<f> | entropy:<f> | margin:<f>
                                   per image: refine the top share f of that image's windows
                                   (rounded up, at least 1 if f > 0)
  grace:<est>:<b>                  Phase 5, learned estimator: refine a window when its predicted
                                   gain is above the threshold that refines a share b of all
                                   windows on the estimator's calibration set (global budget)
  gentropy:<est>:<b>               same global threshold rule on the cheap-pass entropy
  grandom:<b>                      each window independently with probability b
  gonline:<est>:<b>                Phase 6c, non-transductive: same rule, but the threshold is the (1-b) quantile
                                   of the scores of the test windows seen so far (current image included, at most
                                   the last 20000), so no target window is used before it arrives; the estimator's
                                   stored threshold is used until 200 windows have been seen
  gtopk:<est>:<b>                  Phase 6c, no calibration: per image, refine the top share b of its windows by
                                   the learned score
<est> is coco | ade (results/phase5/estimators/grace_<est>.pt under $GRACE_ESTIMATORS,
default $PROJ/results/phase5/estimators) or a path to such a file (estimator/export.py).
Policies are called as policy(base_logits=, boxes=, pooled=, image_size=); the learned ones need
bind(text, query_idx, logit_scale) once (GraceSegmentation does it).
"""
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn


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


def _estimator_path(est):
    p = Path(est)
    if p.suffix == ".pt":
        return p
    root = os.environ.get("GRACE_ESTIMATORS") or Path(os.environ.get("PROJ", ".")) / "results" / "phase5" / "estimators"
    return Path(root) / f"grace_{est}.pt"


def _mlp(layers):
    """[in, h1, ..., hk, 1] -> Linear/GELU/Dropout(0.2), then Linear/GELU per hidden layer, then Linear.
    Same module order (and state_dict keys) as estimator/train.py and estimator/model_search.py."""
    mods = []
    for i, (a, b) in enumerate(zip(layers[:-2], layers[1:-1])):
        mods += [nn.Linear(a, b), nn.GELU()] + ([nn.Dropout(0.2)] if i == 0 else [])
    return nn.Sequential(*mods, nn.Linear(layers[-2], layers[-1]))


class GlobalThresholdPolicy:
    """Refine windows whose score is above a fixed threshold, chosen so that a share b of the
    windows of the calibration set would be refined. kind = learned (GRACE MLP) or entropy."""

    def __init__(self, est, budget, kind="learned", mode="global"):
        ck = torch.load(_estimator_path(est), map_location="cpu")
        self.kind, self.budget, self.ck, self.mode = kind, float(budget), ck, mode
        self.hist = None
        q = ck["calib"][kind]
        self.threshold = float(torch.quantile(q, 1 - self.budget)) if 0 < self.budget < 1 else None
        if kind == "learned":
            # v1: one MLP {"state", "layers"}; v2: seed ensemble {"members": [{"state", "layers", "z"}]},
            # score = mean over members of (out - z_mean) / z_std (z from each member's calibration scores)
            members = ck.get("members") or [{"state": ck["state"], "layers": ck["layers"], "z": (0.0, 1.0)}]
            self.nets = nn.ModuleList([_mlp(m["layers"]) for m in members]).eval()
            for net, m in zip(self.nets, members):
                net.load_state_dict(m["state"])
            self.z = [tuple(map(float, m["z"])) for m in members]
        self.bound = False
        self.timing = os.environ.get("GRACE_TIME_POLICY") == "1"
        self.ms = []
        self.last_scores = None

    def bind(self, text, query_idx, logit_scale):
        self.text, self.query_idx, self.logit_scale = text, query_idx, float(logit_scale)
        dev = text.device
        if self.kind == "learned":
            self.nets = self.nets.to(dev)
            self.mu, self.sd = self.ck["mu"].float().to(dev), self.ck["sd"].float().to(dev)
        self.bound = True
        return self

    @torch.no_grad()
    def scores(self, base_logits, boxes, pooled, image_size):
        from estimator.features import window_features, _class_probs, _entropy
        if self.kind == "entropy":
            p, _ = _class_probs(base_logits, self.logit_scale, self.query_idx)
            return _entropy(p).flatten(1).mean(1)
        H, W = image_size
        f, emb = window_features(base_logits, pooled, self.text, self.query_idx, boxes, H, W, self.logit_scale)
        X = torch.cat([torch.stack([f[k] for k in self.ck["scalar_names"]], 1), emb], 1)
        X = (X - self.mu) / self.sd
        return sum((net(X).squeeze(1) - m) / sd for net, (m, sd) in zip(self.nets, self.z)) / len(self.nets)

    def __call__(self, base_logits, boxes, pooled=None, image_size=None, **_):
        assert self.bound, "call bind(text, query_idx, logit_scale) first"
        if self.timing:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        n = len(boxes)
        if self.budget <= 0:
            mask = torch.zeros(n, dtype=torch.bool, device=base_logits.device)
        elif self.budget >= 1:
            mask = torch.ones(n, dtype=torch.bool, device=base_logits.device)
        else:
            s = self.scores(base_logits, boxes, pooled, image_size)
            self.last_scores = s
            if self.mode == "topk":
                mask = _topk_mask(s, self.budget)
            elif self.mode == "online":
                self.hist = s if self.hist is None else torch.cat([self.hist, s])[-20000:]
                thr = (float(torch.quantile(self.hist.float(), 1 - self.budget)) if len(self.hist) >= 200
                       else self.threshold)
                mask = s > thr
            else:
                mask = s > self.threshold
        if self.timing:
            torch.cuda.synchronize()
            self.ms.append((time.perf_counter() - t0) * 1e3)
        return mask


class BernoulliPolicy:
    def __init__(self, budget, seed=0):
        self.budget, self.gen = float(budget), torch.Generator().manual_seed(seed)

    def __call__(self, base_logits, boxes, **_):
        return torch.rand(len(boxes), generator=self.gen) < self.budget


def make_policy(spec, logit_scale=40.0, seed=0):
    if spec in (True, "all"):
        return True
    if spec in (False, None, "none"):
        return False
    parts = spec.split(":")
    if parts[0] == "grace":
        return GlobalThresholdPolicy(parts[1], parts[2], "learned")
    if parts[0] == "gentropy":
        return GlobalThresholdPolicy(parts[1], parts[2], "entropy")
    if parts[0] == "gonline":
        return GlobalThresholdPolicy(parts[1], parts[2], "learned", "online")
    if parts[0] == "gtopk":
        return GlobalThresholdPolicy(parts[1], parts[2], "learned", "topk")
    if parts[0] == "grandom":
        return BernoulliPolicy(parts[1], seed)
    name, frac = parts
    frac = float(frac)
    if name == "random":
        gen = torch.Generator().manual_seed(seed)
        return lambda base_logits, boxes, **_: _topk_mask(torch.rand(len(boxes), generator=gen), frac)
    if name == "entropy":
        return lambda base_logits, boxes, **_: _topk_mask(window_entropy(base_logits, logit_scale), frac)
    if name == "margin":
        return lambda base_logits, boxes, **_: _topk_mask(window_low_margin(base_logits, logit_scale), frac)
    raise ValueError(f"unknown refine policy {spec!r}")
