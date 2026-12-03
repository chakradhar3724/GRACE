"""Last-layer attention heads that share CLIP layers 1..L-1.

Both NACLIP and ProxyCLIP replace only the final block of CLIP's vision transformer with a
"reduced" block: one custom attention, then out_proj, with no residual and no FFN. The input to
both is ``blk.ln_1(x)`` where x is the output of blocks 1..L-1, and both use the same q/k/v
projection. So the trunk and the qkv projection are computed once per window and shared.

Ported from (pinned commits in baselines/setup_baselines.sh):
  * NACLIP  clip/model.py  VisionTransformer.custom_attn, attn_strategy='naclip', arch='reduced'
  * ProxyCLIP  open_clip/transformer.py  VisionTransformer.custom_attn
  * vanilla CLIP last block (ProxyCLIP's path when no proxy features are given)
Tensors use CLIP's LND layout: (tokens, batch, dim). Token 0 is CLS.
tests/test_heads.py checks each head against the official code.
"""
import math

import torch
import torch.nn.functional as F


def qkv_proj(attn_layer, x):
    """Shared q/k/v projection of the last block. x: (L, B, D) -> three (L, B, D) tensors."""
    return F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)


def _heads(t, bsz, num_heads, head_dim):
    # (L, B, D) -> (B*heads, L, head_dim), same reshaping as nn.MultiheadAttention / both repos
    return t.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)


# ----------------------------------------------------------------------------- NACLIP
def gaussian_window(dim1, dim2, std=1.0):
    constant = 1 / (std * math.sqrt(2))
    ks = []
    for dim in (dim1, dim2):
        start = -(dim - 1) / 2.0
        ks.append(torch.linspace(start * constant, (start + (dim - 1)) * constant, steps=dim, dtype=torch.float))
    dist_square_to_mu = (torch.stack(torch.meshgrid(*ks, indexing="ij")) ** 2).sum(0)
    return torch.exp(-dist_square_to_mu)


def attention_addition(dim1, dim2, window, adjust_for_cls=True):
    m = torch.einsum("ij,kl->ijkl", torch.eye(dim1), torch.eye(dim2))
    m = m.permute((0, 3, 1, 2)).contiguous()
    out = F.conv2d(m.view(-1, dim1, dim2).unsqueeze(1), window.unsqueeze(0).unsqueeze(1), padding="same").squeeze(1)
    out = out.view(dim1 * dim2, dim1 * dim2)
    if adjust_for_cls:
        v_adjusted = torch.vstack([torch.zeros((1, dim1 * dim2)), out])
        out = torch.hstack([torch.zeros((dim1 * dim2 + 1, 1)), v_adjusted])
    return out


class NACLIPHead:
    """Neighbourhood attention (k-k similarity + Gaussian spatial prior), reduced architecture."""

    def __init__(self, gaussian_std=5.0):
        self.gaussian_std = gaussian_std
        self._cache = {}

    def __call__(self, attn_layer, qkv, n_patches):
        """qkv from qkv_proj; n_patches=(gh, gw). Returns (1 + gh*gw, B, D), CLS first."""
        q, k, v = qkv
        num_heads = attn_layer.num_heads
        num_tokens, bsz, embed_dim = k.size()
        head_dim = embed_dim // num_heads
        scale = head_dim ** -0.5
        k = _heads(k, bsz, num_heads, head_dim)
        v = _heads(v, bsz, num_heads, head_dim)

        key = (tuple(n_patches), k.dtype, k.device)
        addition = self._cache.get(key)
        if addition is None:
            window = gaussian_window(*[s * 2 - 1 for s in n_patches], std=self.gaussian_std)
            addition = attention_addition(*n_patches, window).unsqueeze(0).to(k.dtype).to(k.device)
            self._cache[key] = addition

        attn_weights = torch.bmm(k, k.transpose(1, 2)) * scale + addition
        attn_weights = F.softmax(attn_weights, dim=-1)
        out = torch.bmm(attn_weights, v)
        out = out.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
        return attn_layer.out_proj(out)


# ----------------------------------------------------------------------------- vanilla CLIP
def vanilla_last_block(blk, x):
    """Unmodified last block (ProxyCLIP's no-proxy path). x is the block INPUT (not ln_1'd).
    Returns patch tokens only: (gh*gw, B, D)."""
    return blk(x)[1:]


# ----------------------------------------------------------------------------- ProxyCLIP
def proxy_attention(attn_layer, qkv, ex_feats, beta=1.2, gamma=3.0, token_size=(16, 16)):
    """ProxyCLIP proxy attention. ex_feats: (B, C, H, W) VFM features.
    Attention weights come from VFM feature similarity; values are CLIP's v (patch tokens),
    bilinearly resized from the CLIP grid to the VFM grid. Returns (H*W, B, D), no CLS."""
    _, _, v = qkv
    num_heads = attn_layer.num_heads
    _, bsz, embed_dim = v.size()
    head_dim = embed_dim // num_heads
    v = _heads(v, bsz, num_heads, head_dim)

    B, C, H, W = ex_feats.shape
    q_k = F.normalize(ex_feats.flatten(2, 3), dim=1)
    similarity = torch.einsum("b c m, b c n -> b m n", q_k, q_k)
    similarity = (similarity - similarity.mean(dim=(1, 2), keepdim=True) * beta) * gamma
    similarity[similarity < 0.0] = float("-inf")

    mask = similarity.to(v.dtype).unsqueeze(1).repeat(1, num_heads, 1, 1)
    mask = mask.reshape(bsz * num_heads, mask.shape[2], mask.shape[3])
    attn_weights = F.softmax(mask, dim=-1)

    v = v[:, 1:, :].reshape(bsz * num_heads, token_size[0], token_size[1], head_dim).permute(0, 3, 1, 2)
    v = F.interpolate(v, size=(H, W), mode="bilinear", align_corners=False)
    v = v.permute(0, 2, 3, 1).reshape(bsz * num_heads, H * W, head_dim)

    out = torch.bmm(attn_weights, v)
    out = out.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
    return attn_layer.out_proj(out)
