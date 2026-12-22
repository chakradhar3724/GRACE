# GRACE: Gain-guided Refinement with Adaptive Conditional Execution

GRACE makes open-vocabulary semantic segmentation cheaper by refining only the parts of an image that will benefit. This is my master's thesis at the University at Buffalo, and it is still in progress.

![Segmentation results on four datasets, comparing the cheap first pass, GRACE and full refinement](analysis/figures/thesis_qualitative_success.png)

*Selected examples where GRACE helps. Dashed boxes mark the windows it refined. There are also [cases where it fails](analysis/figures/thesis_qualitative_failure.png).*

## The problem

CLIP can label any object from its name, but its segmentation maps are rough. Methods such as ProxyCLIP fix this by running a second model, DINO, on every window of the image. That is expensive, and many windows barely improve.

## How it works

1. A cheap CLIP-only pass segments every window.
2. A small estimator uses that output to predict how much each window would gain from refinement.
3. Only the windows with the highest predicted gain go to the second model.
4. Refined and unrefined windows are merged into the final result.

The decision happens before refinement, so skipped windows never pay for the second model.

## Results

Share of the full refinement gain kept when refining 30% of windows (full validation sets, V100 GPU):

| Dataset | GRACE | Random | Entropy | Speedup over refining everything |
| --- | ---: | ---: | ---: | ---: |
| COCO-Stuff | **61%** | 38% | 21% | 2.05× |
| ADE20K | **67%** | 44% | 29% | 2.24× |

These two estimators were trained on each dataset's own training images. In a stricter test, where the estimator never sees labels from the target dataset, GRACE keeps 53% of the gain on average across 8 benchmarks, against 38% for random and 30% for entropy. At that 30% setting it uses 0.41 of the FLOPs of refining everything.

![Quality against share of windows refined and time per image on COCO-Stuff](analysis/figures/phase5_coco_stuff.png)

## Limits so far

- An estimator trained on COCO-Stuff alone does not transfer to ADE20K.
- Using a smaller DINO model on every window beats selectively using the larger one. GRACE therefore also runs as a cascade: the smaller model everywhere, the larger one on selected windows.
- Per-image entropy is the strongest simple baseline, at 46% of the gain.

## Repository guide

| Folder | Contents |
| --- | --- |
| `grace/` | Shared CLIP trunk, segmentation heads, refinement pipeline and selection policies |
| `estimator/` | Features, models and training for the gain estimator |
| `gain_logging/` | Measures the true gain of each window |
| `eval/` | Evaluation and cost profiling |
| `analysis/` | Plots, ablations and figures |
| `data_prep/`, `configs/`, `splits/` | Dataset setup, settings and fixed image lists |
| `slurm/` | Cluster job scripts |
| `tests/` | CPU checks against the official ProxyCLIP and NACLIP code |

## Running it

The experiments run on a SLURM cluster with NVIDIA GPUs, and datasets are not included.

```bash
git clone https://github.com/chakradhar3724/GRACE.git
cd GRACE
```

Follow [data_prep](data_prep/README.md) for the datasets, [envs](envs/README.md) for the environments and [baselines](baselines/README.md) for the reference code. With the baselines in place, the CPU tests run with:

```bash
python -m pytest tests -q
```

## More detail

[Proposal](docs/proposal.md) · [Phase 0 to 6 report](docs/GRACE_Phase0-6_Full_Report.pdf) · [Working notes and phase status](docs/STATUS.md)

## Built on

[ProxyCLIP](https://github.com/mc-lan/ProxyCLIP), [NACLIP](https://github.com/sinahmr/NACLIP) and [CLIP-DINOiser](https://github.com/wysoczanska/clip_dinoiser).
