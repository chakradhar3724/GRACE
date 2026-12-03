"""REFERENCE (slow, Phase 4 v1) implementation of the estimator features, kept only to test that
estimator/features.py gives the same numbers. The training data in results/phase4 was made with this.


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
    # agreement with the overlapping windows (cheap merged map)
    "disagree_merged",
    # position and image context
    "pos_y", "pos_x", "win_frac", "n_windows", "aspect", "touches_border",
    # window relative to the other windows of the same image
    "rel_entropy", "rel_margin", "rel_flip3",
]


def _class_probs(base, logit_scale, query_idx):
    """(N, Q, gh, gw) logits -> class probabilities (N, C, gh, gw), as ProxyCLIP's postprocess."""
    p = (base.float() * logit_scale).softmax(1)
    C = int(query_idx.max()) + 1
    if C != len(query_idx):
        p = torch.stack([p[:, query_idx == c].max(1).values for c in range(C)], 1)
    return p


def _entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(1)


def _q(x, q):
    return x.flatten(1).quantile(q, dim=1)


@torch.no_grad()
def window_features(base, pooled, text, query_idx, boxes, H, W, logit_scale, merged_arg=None):
    """See module docstring. merged_arg: optional (H, W) argmax of the cheap merged map
    (refine=none); if None, disagree_merged is computed from the windows' own low-res maps."""
    N, Q, gh, gw = base.shape
    dev = base.device
    qp = (base.float() * logit_scale).softmax(1)               # query-level probabilities
    p = _class_probs(base, logit_scale, query_idx)              # (N, C, gh, gw)
    C = p.shape[1]
    ent = _entropy(p)                                           # (N, gh, gw)
    top = p.topk(min(2, C), dim=1)
    marg = top.values[:, 0] - top.values[:, 1]
    arg = top.indices[:, 0]                                     # (N, gh, gw)
    f = {}
    f["entropy"], f["ent_std"] = ent.flatten(1).mean(1), ent.flatten(1).std(1)
    f["ent_q10"], f["ent_q50"], f["ent_q90"] = _q(ent, 0.1), _q(ent, 0.5), _q(ent, 0.9)
    f["margin"], f["margin_q10"], f["margin_q50"] = marg.flatten(1).mean(1), _q(marg, 0.1), _q(marg, 0.5)
    mx = top.values[:, 0]
    f["maxprob"], f["maxprob_q10"] = mx.flatten(1).mean(1), _q(mx, 0.1)

    # class areas of the argmax map
    cells = gh * gw
    hist = F.one_hot(arg.flatten(1), C).sum(1).float() / cells      # (N, C)
    srt = hist.sort(1, descending=True).values
    f["n_classes"] = (hist > 0).sum(1).float()
    f["top1_area"], f["top2_area"] = srt[:, 0], srt[:, 1] if C > 1 else torch.zeros(N, device=dev)
    f["top3_area"] = srt[:, 2] if C > 2 else torch.zeros(N, device=dev)
    f["area_entropy"] = _entropy(hist[:, :, None, None])[:, 0, 0]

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
    p3 = F.avg_pool2d(p, 3, 1, 1, count_include_pad=False)
    p5 = F.avg_pool2d(p, 5, 1, 2, count_include_pad=False)
    a3, a5 = p3.argmax(1), p5.argmax(1)
    f["flip3"] = (a3 != arg).float().mean((1, 2))
    f["flip5"] = (a5 != arg).float().mean((1, 2))
    hist3 = F.one_hot(a3.flatten(1), C).sum(1).float() / cells
    f["flip3_top1_shift"] = (hist3.max(1).values - hist.max(1).values)   # how much the dominant label grows

    # text-space similarity of competing classes (query level, then the best query per class)
    qtop = qp.topk(min(2, Q), dim=1).indices                     # (N, 2, gh, gw)
    t1, t2 = text[qtop[:, 0]].float(), text[qtop[:, 1]].float()  # (N, gh, gw, E)
    f["txt_sim_top12"] = (t1 * t2).sum(-1).flatten(1).mean(1)
    qarg = qtop[:, 0].flatten(1)                                 # (N, cells)
    qhist = F.one_hot(qarg, Q).sum(1).float() / cells            # (N, Q) query areas
    tf = text.float()
    sim = tf @ tf.T                                              # (Q, Q)
    pair = torch.einsum("nq,qr,nr->n", qhist, sim, qhist)        # area-weighted mean similarity
    self_ = (qhist ** 2).sum(1)
    f["txt_sim_present"] = (pair - self_) / (1 - self_).clamp_min(1e-6)
    temb = qhist @ tf                                            # (N, E) area-weighted text embedding
    top1q = qhist.argmax(1)
    f["img_txt_top1"] = (pooled.float() * tf[top1q]).sum(-1)

    # agreement with the overlapping windows
    dis = torch.zeros(N, device=dev)
    if merged_arg is not None:
        for n, (y1, y2, x1, x2) in enumerate(boxes):
            own = F.interpolate(p[n:n + 1], size=(y2 - y1, x2 - x1), mode="bilinear")[0].argmax(0)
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
