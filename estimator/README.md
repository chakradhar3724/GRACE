# estimator/ (Phase 4)

- `features.py`: entropy stats, top-2 margin, #classes, spatial inconsistency, boundary density, pooled CLIP features, window position
- `models.py`: gradient-boosted trees (LightGBM), small MLP (regression / binary / pairwise ranking)
- `train.py`: train on `splits/estimator_train.txt`, select on `estimator_val.txt`
- ConfidNet-style baseline (predicts base error only) for comparison
- Cost budget: under ~2% of one DINO forward pass
