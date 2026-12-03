"""Minimal mmcv 1.x shim for ProxyCLIP's datasets/cvt_coco_object.py.

That converter (from GroupViT) calls mmcv 1.x helpers that moved to mmengine in mmcv 2.x.
convert.sh puts this folder on PYTHONPATH only for that one call, so nothing else sees it.
"""
from mmengine.utils import mkdir_or_exist, track_parallel_progress, track_progress  # noqa: F401
