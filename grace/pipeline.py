"""Shared sliding-window pipeline: one CLIP trunk pass per window, a cheap head on every
window, and the expensive proxy head (VFM pass + proxy attention) only where refine_mask is True.

The window grid, padding, logit upsampling and averaging copy ProxyCLIP's forward_slide /
forward_feature exactly, so:
  * refine everything  -> ProxyCLIP (up to fp16 batching noise)
  * refine nothing     -> the cheap head under ProxyCLIP's protocol
Per-window logits from both heads are returned before merging (needed for Phase 3 gain logging).
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union

import torch
import torch.nn.functional as F

from .heads import NACLIPHead, proxy_attention, qkv_proj, vanilla_last_block

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Trunk:
    """CLIP layers 1..L-1 for a batch of windows, plus the shared last-block inputs."""
    x: torch.Tensor          # (L, B, D) output of blocks 1..L-1 (input of the last block)
    qkv: tuple               # q, k, v of ln_1(x), each (L, B, D)
    grid: tuple              # (gh, gw) CLIP patch grid

    def select(self, idx):
        return Trunk(self.x[:, idx], tuple(t[:, idx] for t in self.qkv), self.grid)


@dataclass
class WindowResult:
    merged: torch.Tensor                    # (1, Q, H, W) averaged logits over the padded input
    boxes: List[tuple]                      # (y1, y2, x1, x2) per window
    refined: torch.Tensor                   # (N,) bool: which windows were refined
    base_logits: torch.Tensor               # (N, Q, gh, gw) cheap-head logits at CLIP grid
    refined_logits: Optional[torch.Tensor]  # (n_refined, Q, I, J) proxy logits at VFM grid
    extras: dict = field(default_factory=dict)


RefineSpec = Union[bool, torch.Tensor, Callable[..., torch.Tensor]]


class WindowPipeline:
    def __init__(self, clip_model, vfm, vfm_name, query_features, base_head="naclip", gaussian_std=5.0,
                 beta=1.2, gamma=3.0, slide_crop=336, slide_stride=112, pad_multiple=56, max_batch=32):
        self.clip = clip_model
        self.visual = clip_model.visual
        self.vfm, self.vfm_name = vfm, vfm_name
        self.text = query_features                 # (Q, D), L2-normalised
        self.base_head = base_head
        self.naclip = NACLIPHead(gaussian_std) if base_head == "naclip" else None
        self.beta, self.gamma = beta, gamma
        self.crop, self.stride = slide_crop, slide_stride
        self.pad_multiple = pad_multiple
        self.max_batch = max_batch
        # cascade (Phase 6): when set, windows the policy does not select are refined by this cheaper VFM
        # (e.g. DINO ViT-B/16) instead of keeping the cheap head; selected windows get self.vfm
        self.vfm_low = None

    # ------------------------------------------------------------------ CLIP trunk
    @torch.no_grad()
    def trunk(self, crops):
        """crops: (B, 3, h, w), CLIP-normalised. Mirrors open_clip VisionTransformer.forward."""
        v = self.visual
        crops = crops.to(self.text.dtype)
        B, _, h, w = crops.shape
        x = v.conv1(crops)
        gh, gw = x.shape[-2:]
        x = x.reshape(B, x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.view(1, 1, -1).expand(B, -1, -1).to(x.dtype)
        x = torch.cat([cls, x], dim=1)
        if x.shape[1] != v.positional_embedding.shape[0]:
            x = x + v.interpolate_pos_encoding(x, h, w).to(x.dtype)
        else:
            x = x + v.positional_embedding.to(x.dtype)
        x = v.patch_dropout(x) if hasattr(v, "patch_dropout") else x
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2)
        for blk in v.transformer.resblocks[:-1]:
            x = blk(x)
        last = v.transformer.resblocks[-1]
        return Trunk(x, tuple(qkv_proj(last.attn, last.ln_1(x))), (gh, gw))

    def features(self, tokens):
        """tokens: (N, B, D) patch tokens -> L2-normalised image features (B, N, E)."""
        v = self.visual
        x = v.ln_post(tokens.permute(1, 0, 2)) @ v.proj
        return x / x.norm(dim=-1, keepdim=True)

    def _project(self, tokens, grid):
        """tokens: (N, B, D) patch tokens -> cosine logits (B, Q, gh, gw)."""
        logits = self.features(tokens) @ self.text.T
        return logits.permute(0, 2, 1).reshape(logits.shape[0], -1, *grid)

    # ------------------------------------------------------------------ heads
    @torch.no_grad()
    def base_tokens(self, t: Trunk):
        last = self.visual.transformer.resblocks[-1]
        if self.base_head == "naclip":
            return self.naclip(last.attn, t.qkv, t.grid)[1:]
        if self.base_head == "vanilla":
            return vanilla_last_block(last, t.x)
        raise ValueError(f"unknown base_head {self.base_head}")

    @torch.no_grad()
    def base(self, t: Trunk):
        return self._project(self.base_tokens(t), t.grid)

    @torch.no_grad()
    def base_and_pooled(self, t: Trunk):
        """Cheap logits (B, Q, gh, gw), plus the mean of the L2-normalised patch features (B, E).
        The logits are computed exactly as base(); the pooled feature is a by-product for the
        Phase 4 benefit estimator."""
        f = self.features(self.base_tokens(t))                     # (B, N, E)
        logits = (f @ self.text.T).permute(0, 2, 1).reshape(f.shape[0], -1, *t.grid)
        return logits, f.float().mean(1)

    @torch.no_grad()
    def vfm_features(self, crops, vfm=None):
        """Expensive VFM pass. Same re-normalisation and feature choice as ProxyCLIP."""
        vfm = vfm or self.vfm
        dev = crops.device
        cm = torch.tensor(CLIP_MEAN, device=dev).view(1, 3, 1, 1)
        cs = torch.tensor(CLIP_STD, device=dev).view(1, 3, 1, 1)
        im = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        is_ = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
        imgs = ((crops.float() * cs + cm) - im) / is_
        imgs = imgs.to(next(vfm.parameters()).dtype)
        H, W = imgs.shape[-2:]
        if self.vfm_name == "dino":
            # ProxyCLIP registers a qkv hook here but only uses the patch tokens of the last layer.
            p = vfm.patch_embed.patch_size
            feat = vfm.get_intermediate_layers(imgs)[0]
            return feat[:, 1:, :].reshape(imgs.shape[0], H // p, W // p, -1).permute(0, 3, 1, 2)
        if self.vfm_name == "dinov2":
            return vfm.get_intermediate_layers(imgs, reshape=True)[0]
        raise ValueError(f"vfm {self.vfm_name} not supported in the shared pipeline (dino, dinov2)")

    @torch.no_grad()
    def refine(self, t: Trunk, crops, vfm=None):
        ex = self.vfm_features(crops, vfm)
        last = self.visual.transformer.resblocks[-1]
        tokens = proxy_attention(last.attn, t.qkv, ex, self.beta, self.gamma, t.grid)
        return self._project(tokens, ex.shape[-2:])

    # ------------------------------------------------------------------ windows
    def windows(self, h_img, w_img):
        """Window boxes exactly as ProxyCLIP/NACLIP forward_slide."""
        h_crop = w_crop = self.crop
        h_stride = w_stride = self.stride
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        boxes = []
        for hi in range(h_grids):
            for wi in range(w_grids):
                y1, x1 = hi * h_stride, wi * w_stride
                y2, x2 = min(y1 + h_crop, h_img), min(x1 + w_crop, w_img)
                boxes.append((max(y2 - h_crop, 0), y2, max(x2 - w_crop, 0), x2))
        return boxes

    def _padsize(self, H, W):
        l = r = t = b = 0
        p = self.pad_multiple
        if W % p:
            lr = p - W % p
            l, r = lr // 2, lr - lr // 2
        if H % p:
            tb = p - H % p
            t, b = tb // 2, tb - tb // 2
        return l, r, t, b

    def _chunks(self, n):
        bs = n if self.max_batch <= 0 else self.max_batch
        for s in range(0, n, bs):
            yield slice(s, min(s + bs, n))

    @torch.no_grad()
    def forward(self, img, refine: RefineSpec = False):
        """img: (1, 3, H, W) CLIP-normalised (MMSeg data_preprocessor output).

        refine: True / False for all / none, a (N,) bool tensor over windows, or a callable
        policy(base_logits=(N,Q,gh,gw), boxes=list, pooled=(N,E), image_size=(H,W)) -> (N,) bool.
        Policies see only the cheap outputs, so skipped windows never touch the VFM.
        """
        assert img.shape[0] == 1, "batch_size must be 1 (as in the baseline configs)"
        _, _, H, W = img.shape
        boxes = self.windows(H, W)
        crops = torch.cat([img[:, :, y1:y2, x1:x2] for (y1, y2, x1, x2) in boxes])
        h, w = crops.shape[-2:]
        pad = self._padsize(h, w)
        if any(pad):
            crops = F.pad(crops, pad)

        # 1) cheap path on every window
        trunks, base, pooled = [], [], []
        for sl in self._chunks(len(boxes)):
            t = self.trunk(crops[sl])
            trunks.append(t)
            b, pl = self.base_and_pooled(t)
            base.append(b)
            pooled.append(pl)
        base = torch.cat(base)
        pooled = torch.cat(pooled)

        # 2) decide
        if isinstance(refine, bool):
            mask = (torch.ones if refine else torch.zeros)(len(boxes), dtype=torch.bool, device=img.device)
        elif callable(refine):
            mask = refine(base_logits=base, boxes=boxes, pooled=pooled, image_size=(H, W)).to(img.device).bool()
        else:
            mask = refine.to(img.device).bool()
        assert mask.shape == (len(boxes),)

        # 3) expensive path only on selected windows
        idx = mask.nonzero().flatten()
        refined = None
        if len(idx):
            # selected windows of each trunk chunk go through the VFM together (<= max_batch each)
            outs = []
            for c, sl in enumerate(self._chunks(len(boxes))):
                local = idx[(idx >= sl.start) & (idx < sl.stop)] - sl.start
                if len(local):
                    outs.append(self.refine(trunks[c].select(local), crops[sl][local]))
            refined = torch.cat(outs)
        low_ref = {}
        if self.vfm_low is not None:
            rest = (~mask).nonzero().flatten()
            for c, sl in enumerate(self._chunks(len(boxes))):
                local = rest[(rest >= sl.start) & (rest < sl.stop)] - sl.start
                if len(local):
                    out = self.refine(trunks[c].select(local), crops[sl][local], self.vfm_low)
                    low_ref.update({int(i) + sl.start: o for i, o in zip(local.tolist(), out)})

        # 4) merge: per-window logits -> padded crop size -> cut pad -> accumulate, as ProxyCLIP
        Q = base.shape[1]
        preds = img.new_zeros((1, Q, H, W))
        count = img.new_zeros((1, 1, H, W))
        ref_pos = {int(i): j for j, i in enumerate(idx.tolist())}
        l, _, t_, _ = pad
        for n, (y1, y2, x1, x2) in enumerate(boxes):
            low = refined[ref_pos[n]] if n in ref_pos else low_ref.get(n, base[n])
            up = F.interpolate(low[None], size=crops.shape[-2:], mode="bilinear")
            if any(pad):
                up = up[:, :, t_:t_ + h, l:l + w]
            preds[:, :, y1:y2, x1:x2] += up.to(preds.dtype)
            count[:, :, y1:y2, x1:x2] += 1
        assert (count == 0).sum() == 0
        return WindowResult(preds / count, boxes, mask, base, refined, {"pooled": pooled})
