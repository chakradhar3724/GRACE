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
import time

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
                 max_window_batch=32, vfm_arch=None, cascade_arch=None, sam_study=None, **kwargs):
        super().__init__(**kwargs)
        if vfm_arch and vfm_arch != "dino_vitb8":
            # Phase 6 baseline: a cheaper refiner (ProxyCLIP hard-codes DINO ViT-B/8), e.g. dino_vits16
            assert self.vfm_model == "dino", vfm_arch
            dev = next(self.clip.parameters()).device
            self.vfm = torch.hub.load("facebookresearch/dino:main", vfm_arch).half().to(dev).eval()
            self.vfm.requires_grad_(False)
        self.vfm_arch = vfm_arch or "dino_vitb8"
        self.refine_spec = refine
        self.policy = make_policy(refine, self.logit_scale, refine_seed)
        self.pipeline = WindowPipeline(
            self.clip, self.vfm, self.vfm_model, self.query_features, base_head=base_head,
            gaussian_std=gaussian_std, beta=self.beta, gamma=self.gamma,
            slide_crop=self.slide_crop, slide_stride=self.slide_stride, max_batch=max_window_batch)
        self.cascade_arch = cascade_arch
        if cascade_arch:
            # cascade: unselected windows refined by a cheaper DINO, selected ones by self.vfm (B/8)
            assert self.vfm_model == "dino", cascade_arch
            dev = next(self.clip.parameters()).device
            low = torch.hub.load("facebookresearch/dino:main", cascade_arch).half().to(dev).eval()
            self.pipeline.vfm_low = low.requires_grad_(False)
        if hasattr(self.policy, "bind"):
            self.policy.bind(self.pipeline.text, self.query_idx, self.logit_scale)
        self.stats = {"images": 0, "windows": 0, "refined": 0}
        # per-image GPU time of pipeline.forward (cheap path + decision + refinement + merge);
        # synchronises once per image, so it is on only when GRACE_TIME=1
        self.timing = os.environ.get("GRACE_TIME") == "1"
        self.forward_ms = []
        # GRACE_FLOPS=1: count matmul/conv FLOPs of pipeline.forward per image with torch.profiler (slow; use --limit)
        self.count_flops = os.environ.get("GRACE_FLOPS") == "1"
        self.gflops = []
        # GRACE_DUMP=<dir> (qualitative figures): per image also run refine-none and refine-all and save the
        # three label maps, the ground truth, the window boxes, the policy's decisions and scores to <dir>/<i>.npz
        self.dump_dir = os.environ.get("GRACE_DUMP")
        # thesis SAM study (image-level gate): sam_study=<estimator>. Per image, keep the prediction of this run
        # (use refine none: the cheap head) and also refine it with Trident's SAM step (grace/sam_refine.py);
        # record per-class areas of both, the image's GRACE score (mean of its windows' learned scores), mean
        # window entropy and SAM time. Saved by save_sam_study() (eval/run_eval.py --sam-study).
        self.sam_study = sam_study
        if sam_study:
            from .policies import GlobalThresholdPolicy
            from .sam_refine import SamRefiner
            dev = next(self.clip.parameters()).device
            self.sam = SamRefiner(dev)
            self.sam_scorer = GlobalThresholdPolicy(sam_study, 0.5, "learned").bind(
                self.pipeline.text, self.query_idx, self.logit_scale)
            self.sam_rec = {k: [] for k in ("area_cheap", "area_sam", "score", "score_max", "entropy",
                                            "n_windows", "sam_ms", "img_path")}

    def predict(self, inputs, data_samples):
        if data_samples is not None:
            metas = [ds.metainfo for ds in data_samples]
        else:
            metas = [dict(ori_shape=inputs.shape[2:])] * inputs.shape[0]
        img = inputs[0].unsqueeze(0) if isinstance(inputs, list) else inputs
        if self.timing:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        if self.count_flops:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
                res = self.pipeline.forward(img, refine=self.policy)
            ops = ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm", "aten::conv2d")
            self.gflops.append(sum(e.flops for e in prof.key_averages() if e.key in ops and e.flops) / 1e9)
        else:
            res = self.pipeline.forward(img, refine=self.policy)
        if self.timing:
            torch.cuda.synchronize()
            self.forward_ms.append((time.perf_counter() - t0) * 1e3)
        self.stats["images"] += 1
        self.stats["windows"] += len(res.boxes)
        self.stats["refined"] += int(res.refined.sum())
        seg_logits = nn.functional.interpolate(res.merged, size=metas[0]["ori_shape"][:2], mode="bilinear")
        out = self.postprocess_result(seg_logits, data_samples)
        if self.dump_dir and data_samples is not None:
            self._dump(img, res, out, data_samples, metas[0])
        if self.sam_study and data_samples is not None:
            self._sam_study(img, res, out[0], metas[0])
        return out

    @staticmethod
    def _areas(pred, gt, n):
        """(4, n) int64: intersect, union, pred, label areas per class (mmseg IoUMetric convention, ignore 255)."""
        v = gt != 255
        pred, gt = pred[v].long(), gt[v].long()
        inter = torch.bincount(pred[pred == gt], minlength=n)[:n]
        ap, al = torch.bincount(pred, minlength=n)[:n], torch.bincount(gt, minlength=n)[:n]
        return torch.stack([inter, ap + al - inter, ap, al]).cpu().numpy()

    @torch.no_grad()
    def _sam_study(self, img, res, ds, meta):
        from .policies import window_entropy
        probs, pred = ds.seg_logits.data, ds.pred_sem_seg.data
        gt = ds.gt_sem_seg.data[0].to(pred.device)
        n = probs.shape[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sam_pred = self.sam(meta["img_path"], pred.clone(), probs)
        torch.cuda.synchronize()
        r = self.sam_rec
        r["sam_ms"].append((time.perf_counter() - t0) * 1e3)
        r["area_cheap"].append(self._areas(pred[0], gt, n))
        r["area_sam"].append(self._areas(sam_pred[0], gt, n))
        s = self.sam_scorer.scores(res.base_logits, res.boxes, res.extras["pooled"], tuple(img.shape[2:]))
        r["score"].append(float(s.mean()))
        r["score_max"].append(float(s.max()))
        r["entropy"].append(float(window_entropy(res.base_logits, self.logit_scale).mean()))
        r["n_windows"].append(len(res.boxes))
        r["img_path"].append(os.path.basename(meta["img_path"]))

    def save_sam_study(self, path):
        import numpy as np
        np.savez_compressed(path, **{k: np.array(v) for k, v in self.sam_rec.items()})

    @torch.no_grad()
    def _dump(self, img, res, out, data_samples, meta):
        import copy
        import numpy as np
        maps = {"pred_gate": out[0].pred_sem_seg.data[0].cpu().numpy()}
        for name, spec in (("pred_none", False), ("pred_all", True)):
            r = self.pipeline.forward(img, refine=spec)
            lg = nn.functional.interpolate(r.merged, size=meta["ori_shape"][:2], mode="bilinear")
            maps[name] = self.postprocess_result(lg, copy.deepcopy(data_samples))[0].pred_sem_seg.data[0].cpu().numpy()
        scores = getattr(self.policy, "last_scores", None)
        os.makedirs(self.dump_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(self.dump_dir, f"{self.stats['images'] - 1:05d}.npz"),
            gt=data_samples[0].gt_sem_seg.data[0].cpu().numpy().astype(np.uint8),
            **{k: v.astype(np.uint8) for k, v in maps.items()},
            boxes=np.array(res.boxes, dtype=np.int32), refined=res.refined.cpu().numpy(),
            scores=(scores.float().cpu().numpy() if scores is not None else np.zeros(0, np.float32)),
            input_hw=np.array(img.shape[2:]), ori_hw=np.array(meta["ori_shape"][:2]),
            img_path=str(meta.get("img_path", "")))

    def refine_rate(self):
        return self.stats["refined"] / max(1, self.stats["windows"])
