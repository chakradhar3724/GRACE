"""MMSeg segmentor for the shared pipeline.

Subclasses the official ProxyCLIPSegmentation so model loading, text embeddings (templates and
class-name files) and post-processing stay byte-for-byte ProxyCLIP's; only the sliding-window
inference is replaced by grace.pipeline.WindowPipeline.

Config (see configs/methods/grace.py):
    model = dict(type='GraceSegmentation', clip_type='openai', model_type='ViT-B/16',
                 vfm_model='dino', base_head='naclip', refine='all', ...)
"""
import os
import sys

import torch
import torch.nn as nn

_PROXY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baselines", "ProxyCLIP")
if _PROXY not in sys.path:
    sys.path.insert(0, _PROXY)

from mmseg.registry import MODELS                      # noqa: E402
from proxyclip_segmentor import ProxyCLIPSegmentation  # noqa: E402

from .pipeline import WindowPipeline                   # noqa: E402
from .policies import make_policy                      # noqa: E402


@MODELS.register_module()
class GraceSegmentation(ProxyCLIPSegmentation):
    def __init__(self, base_head="naclip", gaussian_std=5.0, refine="all", refine_seed=0,
                 max_window_batch=32, **kwargs):
        super().__init__(**kwargs)
        self.refine_spec = refine
        self.policy = make_policy(refine, self.logit_scale, refine_seed)
        self.pipeline = WindowPipeline(
            self.clip, self.vfm, self.vfm_model, self.query_features, base_head=base_head,
            gaussian_std=gaussian_std, beta=self.beta, gamma=self.gamma,
            slide_crop=self.slide_crop, slide_stride=self.slide_stride, max_batch=max_window_batch)
        self.stats = {"images": 0, "windows": 0, "refined": 0}

    def predict(self, inputs, data_samples):
        if data_samples is not None:
            metas = [ds.metainfo for ds in data_samples]
        else:
            metas = [dict(ori_shape=inputs.shape[2:])] * inputs.shape[0]
        img = inputs[0].unsqueeze(0) if isinstance(inputs, list) else inputs
        res = self.pipeline.forward(img, refine=self.policy)
        self.stats["images"] += 1
        self.stats["windows"] += len(res.boxes)
        self.stats["refined"] += int(res.refined.sum())
        seg_logits = nn.functional.interpolate(res.merged, size=metas[0]["ori_shape"][:2], mode="bilinear")
        return self.postprocess_result(seg_logits, data_samples)

    def refine_rate(self):
        return self.stats["refined"] / max(1, self.stats["windows"])
