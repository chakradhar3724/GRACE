"""CPU equivalence tests: grace/ against the OFFICIAL ProxyCLIP and NACLIP code.

Uses small randomly initialised ViTs (no weight downloads), float32. What is checked:
  1. trunk + vanilla last block == ProxyCLIP VisionTransformer.forward without proxy
  2. trunk + proxy head       == ProxyCLIP VisionTransformer.forward with ex_feats
  3. trunk + NACLIP head      == NACLIP VisionTransformer.forward (reduced, naclip, std 5)
  4. pipeline refine=all      == ProxyCLIP forward_slide (its own source code, executed as is)
  5. refine mask: every window takes exactly the head the mask says; batching does not matter
  6. refine=none never calls the VFM

Needs the baseline checkouts (baselines/setup_baselines.sh) or BASELINES=/path/to/clones.
Light deps only: torch, torchvision, einops, ftfy, regex, openpyxl, setuptools<70 (no mmseg).
    python -m pytest tests/test_equivalence.py -q
"""
import ast
import os
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("BASELINES", REPO / "baselines"))
sys.path.insert(0, str(REPO))
if not (BASE / "ProxyCLIP").exists() or not (BASE / "NACLIP").exists():
    pytest.skip("baseline checkouts not found", allow_module_level=True)

from grace.pipeline import WindowPipeline  # noqa: E402


def _import_from(repo, module):
    sys.path.insert(0, str(repo))
    try:
        return __import__(module, fromlist=["*"])
    finally:
        sys.path.remove(str(repo))


oc = _import_from(BASE / "ProxyCLIP", "open_clip.transformer")
# NACLIP's package is also called `clip`; load it under a private name
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "naclip_clip", BASE / "NACLIP" / "clip" / "__init__.py",
    submodule_search_locations=[str(BASE / "NACLIP" / "clip")])
naclip_clip = importlib.util.module_from_spec(_spec)
sys.modules["naclip_clip"] = naclip_clip
_spec.loader.exec_module(naclip_clip)
nm = sys.modules["naclip_clip.model"]

W, LAYERS, HEADS, PATCH, NATIVE, OUT, Q = 64, 3, 4, 16, 224, 32, 7
TOL = dict(atol=1e-5, rtol=1e-4)


class TinyVFM(nn.Module):
    """Stands in for DINOv2: same interface ProxyCLIP uses (patch_embed.patch_size, get_intermediate_layers)."""

    def __init__(self, p=14, c=24):
        super().__init__()
        self.patch_embed = types.SimpleNamespace(patch_size=(p, p))
        self.proj = nn.Conv2d(3, c, p, p)
        self.calls = 0

    def get_intermediate_layers(self, x, reshape=True):
        self.calls += 1
        return [self.proj(x)]


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    vt = oc.VisionTransformer(image_size=NATIVE, patch_size=PATCH, width=W, layers=LAYERS, heads=HEADS,
                              mlp_ratio=4.0, output_dim=OUT,
                              act_layer=oc.QuickGELU).eval()   # as open_clip builds OpenAI weights
    with torch.no_grad():  # random non-trivial params everywhere (default init leaves proj etc. tiny)
        for p in vt.parameters():
            p.normal_(0, 0.2)
    nv = nm.VisionTransformer(NATIVE, PATCH, W, LAYERS, HEADS, OUT).eval()
    missing, unexpected = nv.load_state_dict(vt.state_dict(), strict=False)
    assert not missing, f"NACLIP keys not in open_clip state dict: {missing}"
    nv.set_params("reduced", "naclip", 5.0)
    text = F.normalize(torch.randn(Q, OUT), dim=-1)
    vfm = TinyVFM().eval()
    clip_model = types.SimpleNamespace(visual=vt)
    return vt, nv, text, vfm, clip_model


def make_pipe(models, **kw):
    vt, nv, text, vfm, clip_model = models
    return WindowPipeline(clip_model, vfm, "dinov2", text, **kw)


@pytest.mark.parametrize("size", [224, 336])
def test_vanilla_matches_proxyclip(models, size):
    vt = models[0]
    pipe = make_pipe(models, base_head="vanilla")
    x = torch.randn(2, 3, size, size)
    with torch.no_grad():
        ref = F.normalize(vt(x), dim=-1)                 # (B, N, OUT), no proxy
        ours = pipe.features(pipe.base_tokens(pipe.trunk(x)))
    torch.testing.assert_close(ours, ref, **TOL)


@pytest.mark.parametrize("size", [224, 336])
def test_proxy_matches_proxyclip(models, size):
    vt, _, _, vfm, _ = models
    pipe = make_pipe(models)
    x = torch.randn(2, 3, size, size)
    with torch.no_grad():
        ex = vfm.get_intermediate_layers(x)[0]
        ref = F.normalize(vt(x, ex, 1.2, 3.0), dim=-1)
        t = pipe.trunk(x)
        from grace.heads import proxy_attention
        last = vt.transformer.resblocks[-1]
        ours = pipe.features(proxy_attention(last.attn, t.qkv, ex, 1.2, 3.0, t.grid))
    torch.testing.assert_close(ours, ref, **TOL)


@pytest.mark.parametrize("size", [224, 336])
def test_naclip_head_matches_naclip(models, size):
    _, nv = models[0], models[1]
    pipe = make_pipe(models, base_head="naclip", gaussian_std=5.0)
    x = torch.randn(2, 3, size, size)
    with torch.no_grad():
        ref = F.normalize(nv(x, return_all=True)[:, 1:], dim=-1)
        ours = pipe.features(pipe.base_tokens(pipe.trunk(x)))
    torch.testing.assert_close(ours, ref, **TOL)


def _official_proxyclip(models, crop, stride):
    """Bind ProxyCLIP's own forward_slide / forward_feature / compute_padsize to a stub object."""
    vt, _, text, vfm, _ = models
    src = (BASE / "ProxyCLIP" / "proxyclip_segmentor.py").read_text()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ProxyCLIPSegmentation")
    fns = [f for f in cls.body if isinstance(f, ast.FunctionDef)
           and f.name in ("forward_slide", "forward_feature", "compute_padsize")]
    code = "\n\n".join(ast.get_source_segment(src, f) for f in fns)
    import textwrap
    code = textwrap.dedent(code).replace(".half()", "")     # float32 on CPU; logic unchanged
    from torchvision import transforms
    ns = {"torch": torch, "nn": nn, "F": F}
    exec(compile(code, "proxyclip_segmentor.py", "exec"), ns)

    myutils = _import_from(BASE / "ProxyCLIP", "myutils")
    stub = types.SimpleNamespace(
        clip=types.SimpleNamespace(visual=vt,
                                   encode_image=lambda img, external_feats, beta, gamma: vt(img, external_feats, beta, gamma)),
        vfm=vfm, vfm_model="dinov2", beta=1.2, gamma=3.0, query_features=text, num_queries=Q,
        unnorm=myutils.UnNormalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
        norm=transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    for name in ("forward_slide", "forward_feature", "compute_padsize"):
        setattr(stub, name, types.MethodType(ns[name], stub))
    return lambda img: stub.forward_slide(img, [dict(ori_shape=img.shape[2:])], stride, crop)


@pytest.mark.parametrize("hw,crop", [((224, 300), 224), ((224, 448), 224), ((336, 336), 224)])
def test_refine_all_matches_official_forward_slide(models, hw, crop):
    official = _official_proxyclip(models, crop, 112)
    pipe = make_pipe(models, slide_crop=crop, slide_stride=112)
    img = torch.randn(1, 3, *hw)
    with torch.no_grad():
        ref = official(img)
        ours = F.interpolate(pipe.forward(img, refine=True).merged, size=hw, mode="bilinear")
    torch.testing.assert_close(ours, ref, **TOL)


def test_mask_selects_heads_and_batching_is_irrelevant(models):
    img = torch.randn(1, 3, 224, 560)
    p1 = make_pipe(models, slide_crop=224, max_batch=32)
    p2 = make_pipe(models, slide_crop=224, max_batch=1)
    with torch.no_grad():
        all_ = p1.forward(img, refine=True)
        none = p1.forward(img, refine=False)
        n = len(all_.boxes)
        mask = torch.tensor([i % 2 == 0 for i in range(n)])
        mixed = p1.forward(img, refine=mask)
        mixed_b1 = p2.forward(img, refine=mask)
    assert n == 4 and mixed.refined.tolist() == mask.tolist()
    torch.testing.assert_close(mixed.base_logits, none.base_logits, **TOL)
    torch.testing.assert_close(mixed.refined_logits, all_.refined_logits[mask], **TOL)
    torch.testing.assert_close(mixed_b1.merged, mixed.merged, **TOL)
    # mixed result lies between: equals none where only unrefined windows cover, all where only refined
    H, W = img.shape[2:]
    cover = torch.zeros(n, H, W, dtype=torch.bool)
    for i, (y1, y2, x1, x2) in enumerate(all_.boxes):
        cover[i, y1:y2, x1:x2] = True
    only_unrefined = cover[~mask].any(0) & ~cover[mask].any(0)
    only_refined = cover[mask].any(0) & ~cover[~mask].any(0)
    assert only_unrefined.any() and only_refined.any()
    torch.testing.assert_close(mixed.merged[..., only_unrefined], none.merged[..., only_unrefined], **TOL)
    torch.testing.assert_close(mixed.merged[..., only_refined], all_.merged[..., only_refined], **TOL)


def test_refine_none_never_calls_vfm(models):
    vfm = models[3]
    pipe = make_pipe(models, slide_crop=224)
    before = vfm.calls
    with torch.no_grad():
        res = pipe.forward(torch.randn(1, 3, 224, 448), refine=False)
    assert vfm.calls == before and res.refined_logits is None and not res.refined.any()


def test_policies(models):
    from grace.policies import make_policy
    pipe = make_pipe(models, slide_crop=224)
    img = torch.randn(1, 3, 224, 672)
    with torch.no_grad():
        for spec, k in [("entropy:0.5", 3), ("margin:0.2", 1), ("random:0.34", 2), ("all", 5), ("none", 0)]:
            res = pipe.forward(img, refine=make_policy(spec))
            assert int(res.refined.sum()) == k, spec
