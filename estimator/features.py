"""Phase 4: per-window features for the benefit estimator, from the CHEAP pass only.

Phase 3 showed that confidence alone (entropy, margin) does not predict which windows gain from
DINO refinement. Refinement behaves like an object-aware smoother: it helps when the right label
already dominates a region and hurts when a wrong one does. So besides confidence, the features
describe which labels compete, how fragmented the map is, what a cheap smoothing would change,
how similar the competing classes are in CLIP text space, and where the window sits.

Everything here is computed on the GPU from
    base     (N, Q, gh, gw)  cheap-head cosine logits of the N windows of one image
    pooled   (N, E)          mean L2-normalised CLIP patch feature of each window (the pipeline's
                             WindowResult.extras["pooled"])
    text     (Q, E)          L2-normalised query text embeddings
    boxes, H, W              window boxes in the resized image
and nothing that needs the ground truth or the VFM. All scalar features are dataset-agnostic
(no class ids), so a model trained on COCO-Stuff can be tested on ADE20K.

    scalars, emb = window_features(base, pooled, text, query_idx, boxes, H, W, logit_scale)
    scalars: dict name -> (N,) float tensor  (SCALAR_NAMES, fixed order)
    emb:     (N, 2E) float tensor = [pooled CLIP feature | area-weighted text embedding of the
             predicted classes]
"""
import torch
import torch.nn.functional as F

SCALAR_NAMES = [
    # confidence
    "entropy", "ent_q10", "ent_q50", "ent_q90", "ent_std",
    "margin", "margin_q10", "margin_q50", "maxprob", "maxprob_q10",
    # which labels compete, and how much of the window each holds
    "n_classes", "top1_area", "top2_area", "top3_area", "area_entropy",
    # fragmentation and boundaries of the cheap label map
    "edge_density", "isolated_share", "weak_share",
    # what a cheap smoothing would change (a preview of what refinement does)
    "flip3", "flip5", "flip3_top1_shift",
    # similarity of the competing classes in CLIP text space
    "txt_sim_top12", "txt_sim_present", "img_txt_top1",
    # agreement with the overlapping windows (cheap merged map); OFF by default since Phase 4 v2:
    # it did not help the estimator and cost 2/3 of the feature time (stays 0 unless merged is given)
    "disagree_merged",
    # position and image context
    "pos_y", "pos_x", "win_frac", "n_windows", "aspect", "touches_border",
    # window relative to the other windows of the same image
    "rel_entropy", "rel_margin", "rel_flip3",
]


_SIM = {}   # cache: text tensor id -> (Q, Q) cosine similarity of the query texts


def _class_probs(base, logit_scale, query_idx):
    """(N, Q, gh, gw) logits -> class probabilities (N, C, gh, gw), as ProxyCLIP's postprocess
    (max over the queries of each class), in one scatter instead of a loop over classes."""
    p = (base.float() * logit_scale).softmax(1)
    C = int(query_idx.max()) + 1
    if C == len(query_idx):
        return p, p
    idx = query_idx.view(1, -1, 1, 1).expand_as(p)
    out = p.new_zeros((p.shape[0], C) + p.shape[2:]).scatter_reduce(1, idx, p, "amax", include_self=False)
    return out, p


def _entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(1)


def _text_sim(text):
    key = (text.data_ptr(), tuple(text.shape))
    if key not in _SIM:
        tf = text.float()
        _SIM.clear()
        _SIM[key] = (tf, tf @ tf.T)
    return _SIM[key]


@torch.no_grad()
def window_features(base, pooled, text, query_idx, boxes, H, W, logit_scale, merged_arg=None, merged=None):
    """See module docstring. For disagree_merged give either merged_arg, the (H, W) class map of the
    cheap merged image (refine=none), or merged, its (Q, H, W) logits (the pipeline has them anyway;
    the class map is then one argmax). With neither, disagree_merged is 0."""
    N, Q, gh, gw = base.shape
    dev = base.device
    p, qp = _class_probs(base, logit_scale, query_idx)          # (N, C, gh, gw), query-level probs
    C = p.shape[1]
    ent = _entropy(p)                                           # (N, gh, gw)
    top = p.topk(min(2, C), dim=1)
    marg = top.values[:, 0] - top.values[:, 1]
    arg = top.indices[:, 0]                                     # (N, gh, gw)
    mx = top.values[:, 0]
    f = {}
    f["entropy"], f["ent_std"] = ent.flatten(1).mean(1), ent.flatten(1).std(1)
    f["margin"], f["maxprob"] = marg.flatten(1).mean(1), mx.flatten(1).mean(1)
    qs = torch.stack([ent, marg, mx]).flatten(2).quantile(torch.tensor([0.1, 0.5, 0.9], device=dev), dim=2)  # (3q, 3, N)
    f["ent_q10"], f["ent_q50"], f["ent_q90"] = qs[0, 0], qs[1, 0], qs[2, 0]
    f["margin_q10"], f["margin_q50"], f["maxprob_q10"] = qs[0, 1], qs[1, 1], qs[0, 2]

    # class areas of the argmax map
    cells = gh * gw
    hist = torch.zeros(N, C, device=dev).scatter_add_(1, arg.flatten(1), torch.ones(N, cells, device=dev)) / cells
    srt = hist.topk(min(3, C), dim=1).values
    f["n_classes"] = (hist > 0).sum(1).float()
    f["top1_area"] = srt[:, 0]
    f["top2_area"] = srt[:, 1] if C > 1 else torch.zeros(N, device=dev)
    f["top3_area"] = srt[:, 2] if C > 2 else torch.zeros(N, device=dev)
    f["area_entropy"] = -(hist * hist.clamp_min(1e-12).log()).sum(1)

    # fragmentation: same-class 4-neighbours of each cell
    a = F.pad(arg[:, None].float(), (1, 1, 1, 1), value=-1)[:, 0]
    c = a[:, 1:-1, 1:-1]
    same = ((a[:, :-2, 1:-1] == c).float() + (a[:, 2:, 1:-1] == c).float() +
            (a[:, 1:-1, :-2] == c).float() + (a[:, 1:-1, 2:] == c).float())
    f["edge_density"] = ((arg[:, 1:, :] != arg[:, :-1, :]).float().mean((1, 2)) +
                         (arg[:, :, 1:] != arg[:, :, :-1]).float().mean((1, 2))) / 2
    f["isolated_share"] = (same == 0).float().mean((1, 2))
    f["weak_share"] = (same <= 1).float().mean((1, 2))

    # smoothing preview: how many cells change label when probabilities are box-filtered
    a3 = F.avg_pool2d(p, 3, 1, 1, count_include_pad=False).argmax(1)
    a5 = F.avg_pool2d(p, 5, 1, 2, count_include_pad=False).argmax(1)
    f["flip3"] = (a3 != arg).float().mean((1, 2))
    f["flip5"] = (a5 != arg).float().mean((1, 2))
    hist3 = torch.zeros(N, C, device=dev).scatter_add_(1, a3.flatten(1), torch.ones(N, cells, device=dev)) / cells
    f["flip3_top1_shift"] = hist3.max(1).values - hist.max(1).values   # how much the dominant label grows

    # text-space similarity of competing classes (query level)
    tf, sim = _text_sim(text)                                    # (Q, E), (Q, Q)
    qtop = qp.topk(min(2, Q), dim=1).indices.flatten(2)          # (N, 2, cells)
    f["txt_sim_top12"] = sim[qtop[:, 0], qtop[:, 1]].mean(1)
    qhist = torch.zeros(N, Q, device=dev).scatter_add_(1, qtop[:, 0], torch.ones(N, cells, device=dev)) / cells
    pair = ((qhist @ sim) * qhist).sum(1)                        # area-weighted mean similarity
    self_ = (qhist ** 2).sum(1)
    f["txt_sim_present"] = (pair - self_) / (1 - self_).clamp_min(1e-6)
    temb = qhist @ tf                                            # (N, E) area-weighted text embedding
    f["img_txt_top1"] = (pooled.float() * tf[qhist.argmax(1)]).sum(-1)

    # agreement with the overlapping windows: own upsampled class map vs the cheap merged map
    if merged_arg is None and merged is not None:
        merged_arg = query_idx[merged.argmax(0)]                 # = ProxyCLIP postprocess argmax (prob_thd 0)
    dis = torch.zeros(N, device=dev)
    if merged_arg is not None:
        # only classes whose probability reaches 1/C somewhere can win a bilinear-interpolated
        # argmax (the interpolated probabilities still sum to 1), so the rest are dropped: exact.
        keep = (p.amax((0, 2, 3)) >= 1.0 / C).nonzero().flatten()
        pk = p[:, keep]
        sizes = {(y2 - y1, x2 - x1) for y1, y2, x1, x2 in boxes}
        if len(sizes) == 1:
            h, w = sizes.pop()
            per = max(1, int(2e8 // (len(keep) * h * w * 4)))   # chunk to stay under ~200 MB
            crops = torch.stack([merged_arg[y1:y2, x1:x2] for y1, y2, x1, x2 in boxes])
            for s in range(0, N, per):
                own = keep[F.interpolate(pk[s:s + per], size=(h, w), mode="bilinear").argmax(1)]
                dis[s:s + per] = (own != crops[s:s + per]).float().mean((1, 2))
        else:
            for n, (y1, y2, x1, x2) in enumerate(boxes):
                own = keep[F.interpolate(pk[n:n + 1], size=(y2 - y1, x2 - x1), mode="bilinear")[0].argmax(0)]
                dis[n] = (own != merged_arg[y1:y2, x1:x2]).float().mean()
    f["disagree_merged"] = dis

    # position and context
    bx = torch.tensor(boxes, dtype=torch.float32, device=dev)   # (N, 4) y1 y2 x1 x2
    f["pos_y"] = ((bx[:, 0] + bx[:, 1]) / 2) / H
    f["pos_x"] = ((bx[:, 2] + bx[:, 3]) / 2) / W
    f["win_frac"] = (bx[:, 1] - bx[:, 0]) * (bx[:, 3] - bx[:, 2]) / (H * W)
    f["n_windows"] = torch.full((N,), float(N), device=dev)
    f["aspect"] = torch.full((N,), W / H, device=dev)
    f["touches_border"] = ((bx[:, 0] == 0) | (bx[:, 2] == 0) | (bx[:, 1] == H) | (bx[:, 3] == W)).float()

    for k in ("entropy", "margin", "flip3"):
        f[f"rel_{k}"] = f[k] - f[k].mean()

    assert set(f) == set(SCALAR_NAMES), sorted(set(SCALAR_NAMES) ^ set(f))
    emb = torch.cat([pooled.float(), temb], 1)
    return {k: f[k] for k in SCALAR_NAMES}, emb
