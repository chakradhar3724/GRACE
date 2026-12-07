"""Phase 6e: CLIP-DINOiser (Wysoczanska et al., ECCV 2024) as an MMSeg 1.x segmentor, for the efficiency comparison.

The official code (baselines/clip_dinoiser, commit a954aae) targets MMSeg 0.27 / MMCV 1.6. Its inference path is plain
PyTorch, so the classes below copy it with only the 0.x imports replaced (mmseg.ops.resize -> F.interpolate, no
registry). Everything that sets the numbers is kept as in the official evaluation (main_eval.py, configs/*.yaml,
segmentation/configs/_base_/datasets/*.py):
  - MaskCLIP backbone: OpenCLIP ViT-B-16 laion2b_s34b_b88k, value features of the last block, OpenAI normalisation,
    80 ImageNet prompt templates, softmax(100 * cos) class scores;
  - CLIP-DINOiser head: checkpoints/last.pt (obj_proj 3x3 conv to 256-d on block -3 features, gamma 0.2 weighted
    pooling, bkg_decoder), background filter (FOUND-style, delta 0.99) on VOC21 and COCO-Object only;
  - test: short side 448 (Resize (2048, 448), keep ratio), slide inference crop 448 / stride 224 as MMSeg 0.27's
    EncoderDecoder.slide_inference, bilinear resize to the original size, argmax.
Class names are the dataset's own (MMSeg METAINFO), as the official code uses dataset.CLASSES.
open_clip_torch 2.24.0 is imported from $DINOISER_SITE (default $PROJ/envs/dinoiser_site), outside the grace env.
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

_SITE = os.environ.get("DINOISER_SITE", os.path.join(os.environ.get("PROJ", ""), "envs", "dinoiser_site"))
if os.path.isdir(_SITE) and _SITE not in sys.path:
    sys.path.insert(0, _SITE)

from mmengine.structures import PixelData                          # noqa: E402
from mmseg.models.data_preprocessor import SegDataPreProcessor     # noqa: E402
from mmseg.models.segmentors import BaseSegmentor                  # noqa: E402
from mmseg.registry import MODELS                                  # noqa: E402
from open_clip import create_model_from_pretrained, get_tokenizer  # noqa: E402

REPO = Path(__file__).resolve().parents[1] / "baselines" / "clip_dinoiser"
_spec = importlib.util.spec_from_file_location("dinoiser_templates", REPO / "models/maskclip/utils/prompt_templates.py")
_tmpl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tmpl)
OPENAI_NORMALIZE = T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


def resize(x, size, mode="bilinear", align_corners=False):
    return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)


class MaskClipHead(nn.Module):                     # models/maskclip/maskclip.py
    def __init__(self, model, tokenizer, class_names, in_channels=768, text_channels=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.register_buffer("class_embeddings", self._get_class_embeddings(model, class_names))
        self.proj = nn.Conv2d(in_channels, text_channels, 1, bias=False)
        self.proj.weight = nn.Parameter(model.visual.proj.t()[:, :, None, None].clone())

    @torch.no_grad()
    def _embed_label(self, text_model, label):
        prompts = torch.cat([self.tokenizer(t.format(label)) for t in _tmpl.imagenet_templates])
        out = text_model.encode_text(prompts.to(next(text_model.parameters()).device))
        out /= out.norm(dim=-1, keepdim=True)
        return out.mean(dim=0)

    def _get_class_embeddings(self, text_model, class_names):
        e = torch.stack([self._embed_label(text_model, c) for c in class_names])
        return (e / e.norm(dim=-1, keepdim=True)).squeeze(1)

    def forward(self, v, return_feat=False):
        feat = self.proj(v)
        out = self.cls_seg(feat)
        return (out, feat) if return_feat else out

    def cls_seg(self, feat):
        feat = feat / feat.norm(dim=1, keepdim=True)
        return F.softmax(F.conv2d(feat, self.class_embeddings[:, :, None, None]) * 100, dim=1)


class MaskClip(nn.Module):                         # models/maskclip/maskclip.py
    def __init__(self, class_names, clip_model="ViT-B-16", pretrained="laion2b_s34b_b88k", patch_size=16, img_size=224):
        super().__init__()
        model, _ = create_model_from_pretrained(clip_model, pretrained=pretrained)
        model.eval().cuda()                         # official code embeds the prompts on CPU; same result, faster
        self.decode_head = MaskClipHead(model, get_tokenizer(clip_model), class_names)
        self.patch_size, self.img_size = patch_size, (img_size, img_size)
        self.clip_T = OPENAI_NORMALIZE
        self.hook_features = {}
        self.backbone = model

        def hook_fn_forward(module, input, output):
            self.hook_features["v"] = output
        self.backbone.visual.transformer.resblocks[-2].register_forward_hook(hook_fn_forward)
        self._positional_embd = nn.Parameter(self.backbone.visual.positional_embedding.data.clone())

    @torch.no_grad()
    def extract_feat(self, inputs):
        pos_embed = self.backbone.visual.positional_embedding
        B, C, H, W = inputs.shape
        hw_shape = (H // self.patch_size, W // self.patch_size)
        x_len, pos_len = hw_shape[0] * hw_shape[1], pos_embed.shape[0]
        if x_len != pos_len:
            pos_h, pos_w = self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size
            assert pos_len == pos_h * pos_w + 1, (x_len, pos_len)
            self.backbone.visual.positional_embedding.data = self.resize_pos_embed(
                self._positional_embd[None], hw_shape, (pos_h, pos_w), "bicubic")[0]
        _ = self.backbone(inputs)
        v = self.hook_features["v"]
        v = self.extract_v(v, self.backbone.visual.transformer.resblocks[-1]).permute(1, 0, 2)
        v = self.backbone.visual.ln_post(v)[:, 1:]
        v = v.reshape(B, hw_shape[0], hw_shape[1], -1).permute(0, 3, 1, 2).contiguous()
        self.backbone.visual.positional_embedding.data = self._positional_embd
        return v

    @staticmethod
    def extract_v(x, block):
        y = block.ln_1(x)
        y = F.linear(y, block.attn.in_proj_weight, block.attn.in_proj_bias)
        B, N, C = y.shape
        y = y.view(B, N, 3, C // 3).permute(2, 0, 1, 3).reshape(3 * B, N, C // 3)
        y = F.linear(y, block.attn.out_proj.weight, block.attn.out_proj.bias)
        q, k, v = y.tensor_split(3, dim=0)
        v += x
        v += block.mlp(block.ln_2(v))
        return v

    @staticmethod
    def resize_pos_embed(pos_embed, input_shape, pos_shape, mode):
        pos_h, pos_w = pos_shape
        cls_w = pos_embed[:, 0]
        w = pos_embed[:, (-1 * pos_h * pos_w):].reshape(1, pos_h, pos_w, pos_embed.shape[2]).permute(0, 3, 1, 2)
        w = resize(w, size=input_shape, mode=mode, align_corners=False)
        return torch.cat((cls_w.unsqueeze(1), torch.flatten(w, 2).transpose(1, 2)), dim=1)

    def forward(self, inputs, return_feat=False):
        return self.decode_head(self.extract_feat(self.clip_T(inputs)), return_feat)


class CLIPDINOiser(nn.Module):                     # models/clip_dinoiser/clip_dinoiser.py (CLIP_DINOiser + DinoCLIP)
    def __init__(self, class_names, gamma=0.2, delta=0.99, in_dim=256, feats_idx=-3, patch_size=16):
        super().__init__()
        self.clip_backbone = MaskClip(class_names)
        self.clip_backbone.requires_grad_(False)
        self.gamma, self.delta, self.in_dim, self.vit_patch_size = gamma, delta, in_dim, patch_size
        self.apply_found = False
        self.bkg_decoder = nn.Conv2d(768, 1, (1, 1))
        self.obj_proj = nn.Conv2d(768, in_dim, (3, 3), padding=1, padding_mode="replicate")
        self.train_feats = {}

        def hook(model, input, output):
            self.train_feats["clip_inter"] = output.detach().permute(1, 0, 2)
        self.clip_backbone.backbone.visual.transformer.resblocks[feats_idx].ln_2.register_forward_hook(hook)

    def make_input_divisible(self, x):
        _, _, H, W = x.shape
        p = self.vit_patch_size
        return F.pad(x, (0, (p - W % p) % p, 0, (p - H % p) % p), value=0)

    @staticmethod
    def compute_weighted_pool(feats, corrs):
        B = feats.shape[0]
        h_w, w_w = corrs.shape[-2:]
        if feats.shape[-2:] != (h_w, w_w):
            feats = resize(feats, size=(h_w, w_w))
        ref = torch.einsum("bnij, bcij -> bcn", corrs, feats)
        ref = ref / (corrs.flatten(-2, -1).sum(dim=-1)[:, None] + 1e-6)
        return ref.reshape(B, -1, h_w, w_w)

    @torch.no_grad()
    def forward(self, x):
        x = self.make_input_divisible(x)
        clip_proj_feats = self.clip_backbone(x, return_feat=True)[1]
        B, _, h, w = clip_proj_feats.shape
        clip_feats = self.train_feats["clip_inter"]
        clip_feats = clip_feats[:, 1:].permute(0, 2, 1).reshape(B, clip_feats.shape[-1], h, w)
        proj = self.obj_proj(clip_feats).reshape(B, self.in_dim, -1)
        proj = proj / proj.norm(dim=1, keepdim=True)
        corrs = torch.matmul(proj.permute(0, 2, 1), proj).reshape(B, h * w, h, w)
        preds = self.bkg_decoder(clip_feats / clip_feats.norm(dim=1, keepdim=True))
        preds = F.interpolate(preds, (h, w), mode="bilinear", align_corners=False)
        if self.gamma:
            corrs[corrs < self.gamma] = 0.0
        output = self.clip_backbone.decode_head.cls_seg(self.compute_weighted_pool(clip_proj_feats, corrs))
        if self.apply_found:
            r_hard = (torch.sigmoid(preds).reshape(-1) > 0.5)
            nb_cls = output.shape[1]
            uncertain = (output.max(dim=1)[0] < self.delta).reshape(-1)
            output.reshape(1, nb_cls, -1)[:, 0, uncertain & (~r_hard)] = 1.0      # background class
        return output


@MODELS.register_module()
class ClipDinoiserSegmentation(BaseSegmentor):
    def __init__(self, class_names, apply_found=False, crop=448, stride=224, checkpoint=None):
        super().__init__(data_preprocessor=SegDataPreProcessor(mean=[0.0] * 3, std=[255.0] * 3, bgr_to_rgb=True))
        self.model = CLIPDINOiser(list(class_names))
        ck = torch.load(checkpoint or REPO / "checkpoints" / "last.pt", map_location="cpu")["model_state_dict"]
        missing = self.model.load_state_dict(ck, strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        self.model.apply_found = apply_found
        self.model.eval().cuda()
        self.crop, self.stride = crop, stride
        self.timing = os.environ.get("GRACE_TIME") == "1"
        self.count_flops = os.environ.get("GRACE_FLOPS") == "1"
        self.forward_ms, self.gflops = [], []
        self.stats = {"images": 0, "windows": 0, "refined": 0}

    @torch.no_grad()
    def slide(self, img):
        """MMSeg 0.27 EncoderDecoder.slide_inference with the official encode_decode."""
        _, _, H, W = img.shape
        c, s = self.crop, self.stride
        preds, count = None, img.new_zeros((1, 1, H, W))
        for hi in range(max(H - c + s - 1, 0) // s + 1):
            for wi in range(max(W - c + s - 1, 0) // s + 1):
                y2, x2 = min(hi * s + c, H), min(wi * s + c, W)
                y1, x1 = max(y2 - c, 0), max(x2 - c, 0)
                crop = img[:, :, y1:y2, x1:x2]
                out = resize(self.model(crop), size=crop.shape[-2:])
                if preds is None:
                    preds = img.new_zeros((1, out.shape[1], H, W))
                preds += F.pad(out, (x1, W - x2, y1, H - y2))
                count[:, :, y1:y2, x1:x2] += 1
                self.stats["windows"] += 1
        return preds / count

    def predict(self, inputs, data_samples):
        img = inputs[0].unsqueeze(0) if isinstance(inputs, list) else inputs
        if self.count_flops:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
                logits = self.slide(img)
            ops = ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::conv2d")
            self.gflops.append(sum(e.flops for e in prof.key_averages() if e.key in ops and e.flops) / 1e9)
        else:
            if self.timing:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            logits = self.slide(img)
            if self.timing:
                torch.cuda.synchronize()
                self.forward_ms.append((time.perf_counter() - t0) * 1e3)
        self.stats["images"] += 1
        ori = data_samples[0].metainfo["ori_shape"][:2]
        logits = resize(logits, size=ori)[0]
        data_samples[0].set_data({"seg_logits": PixelData(data=logits),
                                  "pred_sem_seg": PixelData(data=logits.argmax(0, keepdim=True))})
        return data_samples

    def refine_rate(self):
        return None

    def _forward(self, inputs, data_samples=None):
        raise NotImplementedError

    def encode_decode(self, inputs, batch_img_metas):
        raise NotImplementedError

    def extract_feat(self, inputs):
        raise NotImplementedError

    def loss(self, inputs, data_samples):
        raise NotImplementedError
