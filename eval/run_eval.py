#!/usr/bin/env python
"""One entry point for every Phase 2 evaluation run.

Official baselines run their own segmentor and dataset config unchanged; only data_root and
work_dir are set. GRACE runs use ProxyCLIP's dataset configs (its evaluation protocol) with the
shared pipeline from grace/.

    # official reproductions
    python eval/run_eval.py --method proxyclip --dataset voc21
    python eval/run_eval.py --method naclip    --dataset ade20k --pamr off
    python eval/run_eval.py --method sclip     --dataset context60
    # shared pipeline (ProxyCLIP protocol)
    python eval/run_eval.py --method grace --dataset voc21 --refine all     # must match proxyclip
    python eval/run_eval.py --method grace --dataset voc21 --refine none    # cheap head alone
    python eval/run_eval.py --method grace --dataset voc21 --refine entropy:0.3

Writes <out>/metrics.json (mIoU, aAcc, refine rate, settings, commit hashes, GPU, wall time).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "baselines"

# our dataset name -> (config file stem in the baseline repos, folder under $DATA)
DATASETS = {
    "voc21": ("voc21", "VOCdevkit/VOC2012"),
    "voc20": ("voc20", "VOCdevkit/VOC2012"),
    "context60": ("context60", "VOCdevkit/VOC2010"),
    "context59": ("context59", "VOCdevkit/VOC2010"),
    "coco_stuff": ("coco_stuff164k", "coco_stuff164k"),
    "coco_object": ("coco_object", "coco_stuff164k"),
    "ade20k": ("ade20k", "ade/ADEChallengeData2016"),
    "cityscapes": ("city_scapes", "cityscapes"),
}
# method -> (repo dir, modules to import for MMSeg registration)
METHODS = {
    "proxyclip": ("ProxyCLIP", ["custom_datasets", "proxyclip_segmentor"]),
    "naclip": ("NACLIP", ["custom_datasets", "naclip"]),
    "sclip": ("SCLIP", ["custom_datasets", "clip_segmentor"]),
    "grace": ("ProxyCLIP", ["custom_datasets", "grace.segmentor"]),
    # Phase 6e: CLIP-DINOiser, official inference ported to MMSeg 1.x (grace/clip_dinoiser_seg.py); ProxyCLIP's
    # dataset configs with the official CLIP-DINOiser test size (short side 448, slide 448 / 224)
    "clipdinoiser": ("ProxyCLIP", ["custom_datasets", "grace.clip_dinoiser_seg"]),
}


def git_hash(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _ms_stats(ms):
    if not ms:
        return None
    import numpy as np
    ms = np.array(ms[5:] if len(ms) > 20 else ms)          # drop warm-up images
    return {"median": round(float(np.median(ms)), 2), "mean": round(float(ms.mean()), 2), "n": int(len(ms))}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--data", default=os.environ.get("DATA"), help="dataset root (default $DATA)")
    ap.add_argument("--out", help="output dir (default $PROJ/outputs/phase2/<method>[_tag]/<dataset>)")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. pamr_on")
    # shared settings
    ap.add_argument("--clip", default="openai:ViT-B/16", help="ProxyCLIP/GRACE CLIP as pretrained:arch")
    ap.add_argument("--vfm", default="dino", choices=["dino", "dinov2"],
                    help="proxy VFM: dino = DINO ViT-B/8 (ProxyCLIP repo default), dinov2 = ViT-B/14-reg")
    ap.add_argument("--prob-thd", type=float, help="override the config's background threshold")
    ap.add_argument("--perimage", action="store_true",
                    help="also save per-image class areas and Boundary IoU to <out>/perimage.npz (grace/metrics.py)")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N images (debug)")
    # GRACE
    ap.add_argument("--refine", default="all",
                    help="all | none | random:f | entropy:f | margin:f | grace:<est>:b | gentropy:<est>:b | grandom:b")
    ap.add_argument("--base-head", default="naclip", choices=["naclip", "vanilla"])
    ap.add_argument("--vfm-arch", help="GRACE refiner DINO variant (default dino_vitb8): dino_vits16 | dino_vits8 | dino_vitb16")
    ap.add_argument("--cascade-arch", help="cascade: refine unselected windows with this cheaper DINO (e.g. dino_vitb16)")
    ap.add_argument("--sam-study", metavar="EST",
                    help="thesis SAM study: also refine each image with Trident's SAM step and score it with this "
                         "estimator; writes <out>/sam_study.npz (use with --refine none)")
    ap.add_argument("--slide-stride", type=int, help="override the config's sliding-window stride (fewer windows)")
    ap.add_argument("--window-batch", type=int, default=32, help="windows per forward (0 = all)")
    # NACLIP
    ap.add_argument("--pamr", default="off", choices=["on", "off"], help="NACLIP post-processing")
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.data:
        sys.exit("set --data or $DATA (source envs/env_vars.sh)")
    repo_dir, modules = METHODS[args.method]
    repo = BASE / repo_dir
    cfg_stem, data_sub = DATASETS[args.dataset]
    name = args.method + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out or Path(os.environ.get("PROJ", ".")) / "outputs" / "phase2" / name / args.dataset).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # The baseline configs use paths relative to their repo (./configs/cls_*.txt), so run from there.
    os.chdir(repo)
    sys.path[:0] = [str(repo), str(REPO)]
    import importlib
    for m in modules:
        importlib.import_module(m)
    from mmengine.config import Config
    from mmengine.runner import Runner

    cfg = Config.fromfile(str(repo / "configs" / f"cfg_{cfg_stem}.py"))
    cfg.work_dir = str(out)
    cfg.test_dataloader.dataset.data_root = str(Path(args.data) / data_sub)
    if args.limit:
        cfg.test_dataloader.dataset.indices = args.limit
    cfg.test_dataloader.num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    if args.perimage:
        import grace.metrics  # noqa: F401  (registers GraceIoUMetric)
        cfg.test_evaluator = dict(type="GraceIoUMetric", iou_metrics=["mIoU"], perimage=str(out / "perimage.npz"))
    cfg.default_hooks.visualization = dict(type="SegVisualizationHook", draw=False)

    m = cfg.model
    if args.method in ("proxyclip", "grace"):
        pretrained, arch = args.clip.split(":")
        m.clip_type, m.model_type, m.vfm_model = pretrained, arch, args.vfm
    if args.method == "grace":
        m.type = "GraceSegmentation"
        m.base_head, m.refine, m.max_window_batch = args.base_head, args.refine, args.window_batch
        if args.vfm_arch:
            m.vfm_arch = args.vfm_arch
        if args.cascade_arch:
            m.cascade_arch = args.cascade_arch
        if args.sam_study:
            m.sam_study = args.sam_study
    if args.method == "clipdinoiser":
        from mmseg.registry import DATASETS as DS_REG
        classes = DS_REG.get(cfg.test_dataloader.dataset.type).METAINFO["classes"]
        # background filter on VOC21 and COCO-Object only, as the official main_eval.py
        cfg.model = dict(type="ClipDinoiserSegmentation", class_names=list(classes),
                         apply_found=args.dataset in ("voc21", "coco_object"))
        m = cfg.model
        for step in cfg.test_dataloader.dataset.pipeline:
            if step["type"] == "Resize":
                step["scale"] = (2048, 448)
    if args.slide_stride:
        m.slide_stride = args.slide_stride
    if args.method == "naclip":
        # as NACLIP's test_all.sh: reduced arch, naclip attention, std 5; PAMR as requested
        m.arch, m.attn_strategy, m.gaussian_std = "reduced", "naclip", 5.0
        m.pamr_steps = 10 if args.pamr == "on" else 0
    if args.prob_thd is not None:
        m.prob_thd = args.prob_thd

    runner = Runner.from_cfg(cfg)
    t0 = time.time()
    metrics = runner.test()
    wall = time.time() - t0

    import torch
    model = runner.model.module if hasattr(runner.model, "module") else runner.model
    record = {
        "method": name, "dataset": args.dataset, "metrics": {k: float(v) for k, v in metrics.items()},
        "refine": args.refine if args.method == "grace" else None,
        "refine_rate": model.refine_rate() if hasattr(model, "refine_rate") else None,
        "window_stats": getattr(model, "stats", None),
        "model_cfg": {k: v for k, v in m.items() if isinstance(v, (str, int, float, bool, type(None)))},
        "commits": {"grace": git_hash(REPO), repo_dir: git_hash(repo)},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "limit": args.limit, "wall_seconds": round(wall, 1),
        "forward_ms": _ms_stats(getattr(model, "forward_ms", [])),
        "gflops": ({"mean": round(sum(model.gflops) / len(model.gflops), 3), "n": len(model.gflops)}
                   if getattr(model, "gflops", None) else None),
        "policy_ms": _ms_stats(getattr(getattr(model, "policy", None), "ms", [])),
        "policy_threshold": getattr(getattr(model, "policy", None), "threshold", None),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    if getattr(model, "sam_study", None):
        model.save_sam_study(out / "sam_study.npz")
    (out / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record["metrics"]), "->", out / "metrics.json")


if __name__ == "__main__":
    main()
