"""Phase 6d: IoUMetric that also keeps per-image statistics and Boundary IoU.

GraceIoUMetric gives the same mIoU as mmseg's IoUMetric (it sums the same per-image areas). In addition it
  - computes Boundary IoU per class and image (Cheng et al., CVPR 2021): the boundary of a mask is the part within
    d = max(1, round(0.02 * image diagonal)) pixels of its edge (image border counts as edge); per class,
    intersection = |Gb & Pb| and union = |Gb | Pb|, summed over images; bIoU = mean over classes, as mIoU;
  - writes every image's per-class areas to <perimage> (compressed .npz) so mIoU can be bootstrapped over images
    and runs compared image by image (images are in the same order in every run of a dataset).
Used by eval/run_eval.py --perimage <file>.
"""
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F
from mmseg.evaluation import IoUMetric
from mmseg.registry import METRICS


def _erode(m, d):
    """m: (C, H, W) float {0, 1}. Pixels whose (2d+1)^2 neighbourhood lies inside the mask; outside the image = 0."""
    inv = F.pad(1 - m, (d, d, d, d), value=1.0)[None]
    inv = F.max_pool2d(inv, (2 * d + 1, 1), stride=1)
    inv = F.max_pool2d(inv, (1, 2 * d + 1), stride=1)
    return 1 - inv[0]


def boundary_iu(pred, label, num_classes, ignore_index, ratio=0.02):
    """Per-class boundary intersection and union for one image. pred, label: (H, W) long tensors."""
    H, W = label.shape
    d = max(1, int(round(ratio * (H * H + W * W) ** 0.5)))
    valid = label != ignore_index
    cls = torch.unique(torch.cat([label[valid], pred[valid]]))
    cls = cls[(cls >= 0) & (cls < num_classes)]
    bi = torch.zeros(num_classes, dtype=torch.float64)
    bu = torch.zeros(num_classes, dtype=torch.float64)
    for chunk in cls.split(16):
        g = (label[None] == chunk[:, None, None]).float()
        p = (pred[None] == chunk[:, None, None]).float()
        gb = (g - _erode(g, d)) * valid
        pb = (p - _erode(p, d)) * valid
        bi[chunk.cpu()] = (gb * pb).flatten(1).sum(1).double().cpu()
        bu[chunk.cpu()] = ((gb + pb) > 0).flatten(1).sum(1).double().cpu()
    return bi, bu


@METRICS.register_module()
class GraceIoUMetric(IoUMetric):
    def __init__(self, perimage=None, **kw):
        super().__init__(**kw)
        self.perimage = perimage
        self.names = []

    def process(self, data_batch, data_samples):
        n0 = len(self.results)
        super().process(data_batch, data_samples)
        num_classes = len(self.dataset_meta["classes"])
        for k, s in enumerate(data_samples):
            pred = s["pred_sem_seg"]["data"].squeeze()
            label = s["gt_sem_seg"]["data"].squeeze().to(pred)
            bi, bu = boundary_iu(pred.long(), label.long(), num_classes, self.ignore_index)
            self.results[n0 + k] = tuple(self.results[n0 + k]) + (bi, bu)
            self.names.append(osp.basename(s.get("img_path", str(n0 + k))))

    def compute_metrics(self, results):
        def arr(v):
            return (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)).astype(np.float64)
        r = [np.stack([arr(x[i]) for x in results]) for i in range(6)]
        ret = super().compute_metrics([x[:4] for x in results])
        bi, bu = r[4].sum(0), r[5].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ret["bIoU"] = float(np.round(np.nanmean(bi / bu) * 100, 2))
        if self.perimage:
            np.savez_compressed(self.perimage, names=np.array(self.names), **{
                k: v.astype(np.int64) for k, v in zip(("inter", "union", "pred", "label", "binter", "bunion"), r)})
        return ret
