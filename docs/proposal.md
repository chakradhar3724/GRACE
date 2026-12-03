# GRACE: Gain-guided Refinement with Adaptive Conditional Execution

## Abstract

Open-vocabulary semantic segmentation (OVSS) labels every pixel of an image using categories given as free text, instead of a fixed list learned during training. The best training-free OVSS methods pair CLIP, which connects images and language, with a second vision foundation model such as DINOv2 or SAM, which adds the spatial detail CLIP lacks. These methods run the expensive second model on every region of every image, even though it improves only some regions. In ProxyCLIP, for example, the DINO branch raises compute from about 44 to 81 GFLOPs relative to a CLIP-only method. This work proposes an expected-benefit-guided conditional refinement framework. A lightweight estimator examines the cheap CLIP-only prediction for each image window and predicts how much refinement would improve it. The expensive branch then runs only on windows where the predicted gain justifies the cost. Because the estimator is trained on the measured improvement from refinement rather than on prediction confidence, it learns which regions refinement can actually fix. The approach aims to keep most of the accuracy of full refinement at a fraction of its computational cost.

## Introduction

Semantic segmentation assigns a class label to every pixel in an image and supports applications such as autonomous driving, robotics and medical imaging. Traditional segmentation models are trained on a fixed set of categories and cannot recognise anything outside that set. Vision-language models such as CLIP removed this limitation. Trained on large collections of image-caption pairs, CLIP can recognise a category from its name alone, which allows segmentation with an open vocabulary.

CLIP, however, was trained to match whole images with text, not to locate objects precisely, so its segmentation maps are often noisy and its boundaries imprecise. Self-supervised vision foundation models such as DINOv2 capture object structure and boundaries well but have no link to language. Recent methods combine the two: CLIP provides the meaning and DINOv2 or SAM provides the structure. This combination achieves state-of-the-art accuracy without additional training.

The improvement comes at a significant cost. These methods run a second large model on every image window, although many windows are already segmented correctly by CLIP alone, and in others refinement brings little or no improvement. Existing adaptive methods either decide how to combine outputs after refinement has already been computed, or save compute in other ways, such as skipping classes or using a smaller model. None of them predicts, before running the refinement, whether it will actually help.

This work addresses that gap. It investigates whether the benefit of structural refinement can be predicted from the cheap CLIP-only output, and whether this prediction can be used to skip unnecessary refinement. An important point is that uncertainty is not the same as benefit: CLIP may be unsure about a region that refinement cannot fix, and confident about a boundary that refinement would correct. A selector trained to predict improvement directly may therefore outperform one based on confidence, especially on unseen categories and datasets.

## Literature Survey

**ProxyCLIP** (Lan et al., ECCV 2024) is a training-free method that improves CLIP's segmentation by replacing its final-layer attention with spatial correspondences from a vision foundation model such as DINOv2. The foundation model acts as a proxy that tells CLIP which image patches belong together, while CLIP keeps its language understanding. ProxyCLIP raised average mIoU across eight benchmarks from 40.3% to 44.4%. However, it runs the extra backbone on every window, which almost doubles computation compared with CLIP-only methods.

**CLIP-DINOiser** (Wysoczańska et al., ECCV 2024) improves CLIP's dense features using localisation knowledge from DINO. Its key finding is that DINO's useful spatial properties can be learned directly from CLIP features with two lightweight convolutional layers. As a result, it needs only a single CLIP forward pass at inference and no DINO pass. This makes it an important efficiency baseline for any method that aims to reduce refinement cost.

**Talk2DINO** (Barsellotti et al., ICCV 2025) takes the opposite approach to CLIP-based methods. It learns a mapping from CLIP's text embeddings into DINOv2's patch-feature space, so that DINOv2 itself can perform open-vocabulary segmentation. During training it uses DINOv2's attention maps to select informative patches for alignment. This work shows that combining CLIP language features with DINOv2 visual features is already well established.

**LPOSS** (Stojnić et al., CVPR 2025) is a training-free method that refines CLIP's patch-level predictions using label propagation. It builds a graph from the affinities of a vision model and propagates labels first between patches and then between pixels to sharpen boundaries. It processes the whole image at once rather than in sliding windows. Like ProxyCLIP, it applies refinement uniformly across the image.

**Trident** (Shi et al., ICCV 2025) combines three foundation models: CLIP, DINO and SAM. CLIP and DINO features are extracted from sub-images and joined, SAM's encoder provides global correlations, and CLIP's coarse output is converted into prompts for a SAM-based refinement step. Trident raised the eight-benchmark average from 44.4 to 48.6 mIoU, but the authors report that SAM considerably increases memory use and inference time.

**Feedback Self-adaptive Attention** (Chi et al., ICCV 2025) observes that improvements made to CLIP's intermediate attention are not always preserved in its final predictions. It feeds relationships derived from the output predictions back into the intermediate attention layers. It also uses confidence-based pruning to keep only reliable relationships. This shows that confidence-guided, selective refinement already exists, although the selection happens inside the refinement rather than deciding whether to run it.

**DR-Seg** (Feng et al., arXiv 2026) addresses open-vocabulary segmentation of remote-sensing images. It separates CLIP's features into semantic and structural parts, refines the structural part with DINO-guided graph rectification, and combines the original and refined predictions using uncertainty-guided fusion. Because fusion happens after both branches are computed, the cost of refinement is always paid.

**HOPS** (Li et al., CVPR 2026) applies semantic and structural attention to open-vocabulary part segmentation, where the goal is to segment object parts rather than whole objects. It uses an attention-aware filtering module to remove irrelevant activations and an affinity-guided module to complete under-segmented parts. It shows that combining CLIP semantics with DINO structure is an active direction for fine-grained tasks, but it focuses on accuracy rather than efficiency.

**Dynamic Token Pruning** (Tang et al., ICCV 2023) speeds up vision-transformer segmentation by letting "easy" tokens exit the network early once their prediction is confident. It reduces computation by 20–35% without loss of accuracy. This demonstrates that skipping computation based on confidence can produce real savings in segmentation, although the method was designed for closed-vocabulary models.

**ActiveSAM** (Tien and Shen, arXiv 2026) improves the efficiency of SAM 3 for open-vocabulary segmentation. A low-resolution preview first estimates which classes are likely present in the image, and full-resolution masks are then decoded only for those classes. It reports speed-ups of 7.3–12.2× on large-vocabulary datasets. It saves computation by skipping classes, not by skipping refinement.

**AdaDINO** (Zhao et al., arXiv 2026) builds a family of DINO-based networks of different sizes for open-vocabulary perception on edge devices. A learned regressor predicts how much accuracy each network would retain, based on the set of class names, and selects the cheapest one that meets a tolerance. This cuts computation by about 37% at matched accuracy. It is the closest example of predicting accuracy before deciding, but it uses the class vocabulary rather than image evidence.

**When Does Confidence-Based Cascade Deferral Suffice?** (Jitkrittum et al., NeurIPS 2023) studies systems in which a cheap model handles easy inputs and passes hard ones to an expensive model. The authors show that deciding by confidence works well in many cases but can fail when the expensive model is a specialist or when test data differs from training data. In those cases, a learned deferral rule performs better. This provides the theoretical motivation for this work, since open-vocabulary segmentation naturally involves unseen categories.

**ConfidNet** (Corbière et al., NeurIPS 2019) trains a small network to predict whether a model's prediction is correct, instead of relying on the maximum softmax probability. On segmentation it detects errors slightly better than standard confidence. It predicts the error of a single model, whereas this work needs to predict the improvement between two models, the base and the refined output. ConfidNet therefore serves as a useful baseline.

**Summary.** The reviewed work shows that combining CLIP with structural foundation models, selective refinement and efficient inference are each well established. However, no existing method predicts the benefit of structural refinement before running it in open-vocabulary segmentation, and uses that prediction to avoid unnecessary computation. This is the gap addressed by the proposed work.

## Proposed Methodology

The proposed framework divides inference into a cheap path that always runs and an expensive path that runs only when it is expected to help. Each input image is split into overlapping sliding windows. A CLIP-only method such as NACLIP or SCLIP produces an initial segmentation for every window at low cost.

A lightweight benefit estimator then analyses each window's initial prediction. It uses simple features computed from the CLIP output, such as prediction entropy, the margin between the top two classes, the number of predicted classes, spatial inconsistency between neighbouring patches, and pooled CLIP features. From these, it predicts the improvement that refinement would bring to that window. Because the features do not depend on specific class names, the estimator can be applied to unseen categories.

The estimator is trained on a labelled dataset, COCO-Stuff, by running both the base and the refined models on each window and measuring the actual improvement in accuracy. It therefore learns which windows refinement can truly correct, rather than which windows merely appear uncertain. Gradient-boosted trees and a small neural network will be compared as estimator models.

At inference time, windows are ranked by predicted gain. Only windows whose predicted gain exceeds a threshold, or which fall within a fixed computation budget, are passed to the expensive refinement branch, such as DINOv2 proxy attention as in ProxyCLIP. Refined and unrefined windows are then merged into the final segmentation map. Since the decision is made before refinement, skipped windows never invoke the second model, which produces real savings in computation.

Before the estimator is built, an oracle study will check the feasibility of the idea. It will measure the true gain for each window and test whether a perfect selector could preserve most of the accuracy while refining only a fraction of windows. The proposed method will then be evaluated on eight standard benchmarks, including Pascal VOC, Pascal Context, COCO-Object, ADE20K and Cityscapes. It will be compared against CLIP-only segmentation, always-refine methods, random selection, confidence-based selection and lightweight alternatives such as CLIP-DINOiser. Evaluation will use mIoU, boundary accuracy, refinement rate, inference latency and FLOPs.

## Conclusion

Open-vocabulary semantic segmentation has improved considerably by combining CLIP's language understanding with the structural strengths of vision foundation models such as DINOv2 and SAM. However, current methods apply expensive structural refinement uniformly, even though its benefit varies widely across image regions. The literature shows that semantic–structural fusion, uncertainty-guided refinement and efficient inference are well studied, but no existing method predicts the benefit of refinement before running it. This work proposes a benefit-guided conditional refinement framework in which a lightweight estimator decides which windows are worth refining. If successful, the approach will maintain most of the accuracy of full refinement while reducing computational cost. Even if the learned estimator performs similarly to confidence-based selection, the study will provide useful insight into when and where structural refinement helps open-vocabulary segmentation.

## References

1. M. Lan et al., "ProxyCLIP: Proxy Attention Improves CLIP for Open-Vocabulary Segmentation," ECCV, 2024.
2. M. Wysoczańska et al., "CLIP-DINOiser: Teaching CLIP a Few DINO Tricks for Open-Vocabulary Semantic Segmentation," ECCV, 2024.
3. L. Barsellotti et al., "Talking to DINO: Bridging Self-Supervised Vision Backbones with Language for Open-Vocabulary Segmentation," ICCV, 2025.
4. V. Stojnić et al., "LPOSS: Label Propagation Over Patches and Pixels for Open-vocabulary Semantic Segmentation," CVPR, 2025.
5. Y. Shi, M. Dong and C. Xu, "Harnessing Vision Foundation Models for High-Performance, Training-Free Open Vocabulary Segmentation (Trident)," ICCV, 2025.
6. S. Hajimiri et al., "Pay Attention to Your Neighbours: Training-Free Open-Vocabulary Semantic Segmentation (NACLIP)," WACV, 2025.
7. "Structure-Aware Feature Rectification with Region Adjacency Graphs for Training-Free Open-Vocabulary Semantic Segmentation," arXiv:2512.07360, 2025.
8. T. D. Tien and Z. Shen, "ActiveSAM: Image-Conditional Class Pruning for Fast and Accurate Open-Vocabulary Segmentation," arXiv:2606.16996, 2026.
9. Y. Zhao et al., "AdaDINO: Context-Adaptive DINO-Distilled Vision Foundation Models for Efficient Open-Vocabulary Edge Inference," arXiv:2604.15622, 2026.
10. S. Cho et al., "CAT-Seg: Cost Aggregation for Open-Vocabulary Semantic Segmentation," CVPR, 2024.
11. A. Kirillov et al., "PointRend: Image Segmentation as Rendering," CVPR, 2020.
12. C. Huynh et al., "Progressive Semantic Segmentation (MagNet)," CVPR, 2021.
13. Q. Tang et al., "Dynamic Token Pruning in Plain Vision Transformers for Semantic Segmentation," ICCV, 2023.
14. Z. Chi et al., "Plug-in Feedback Self-adaptive Attention in CLIP for Training-free Open-Vocabulary Segmentation," ICCV, 2025.
15. J. Feng et al., "Decouple and Rectify: Semantics-Preserving Structural Enhancement for Open-Vocabulary Remote Sensing Segmentation," arXiv:2604.02010, 2026.
16. X. Li et al., "HOPS: Hierarchical Open-vocabulary Part Segmentation with Attention-Aware Filtering and Affinity-Guided Enhancement," CVPR, 2026.
17. "SCI-CLIP: Segment-Centric Inference with Reference Memory for Training-Free Open-Vocabulary Segmentation," arXiv:2608.05627, 2026.
18. "Puzzle: One Pass Is Not Enough for Open-Vocabulary Remote Sensing Segmentation," arXiv:2611.19146, 2026.
19. W. Jitkrittum et al., "When Does Confidence-Based Cascade Deferral Suffice?," NeurIPS, 2023.
20. N. Gupta et al., "Language Model Cascades: Token-Level Uncertainty and Beyond," ICLR, 2024.
21. C. Corbière et al., "Addressing Failure Prediction by Learning Model Confidence (ConfidNet)," NeurIPS, 2019.
22. T. DeVries and G. W. Taylor, "Leveraging Uncertainty Estimates for Predicting Segmentation Quality," arXiv:1807.00502, 2018.
23. D. Yoo and I. S. Kweon, "Learning Loss for Active Learning," CVPR, 2019.
