#!/usr/bin/env python
"""Phase 5 check: the gated pipeline's learned scores (grace/policies.py, computed live on the GPU)
equal the offline scores of the same estimator on the logged Phase 4 features (estimator/export.py).
Writes name,win,score for the first --limit images of the split; compare on the laptop with
    python estimator/check_policy.py --compare results/phase5/check/policy_scores_coco.csv results/phase4/oracle_coco results/phase5/estimators/grace_coco.pt

    python estimator/check_policy.py --dataset coco_stuff --data $LOCAL --est coco --limit 30 --out $PROJ/results/phase5/check
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "gain_logging")]


def live():
    import torch
    import run as R
    est = sys.argv.pop(sys.argv.index("--est") + 1); sys.argv.remove("--est")
    args = R.parse_args()
    model, loader, names = R.build(args)
    from grace.policies import GlobalThresholdPolicy
    pol = GlobalThresholdPolicy(est, 0.3).bind(model.pipeline.text, model.query_idx, model.logit_scale)
    rows = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            data = model.data_preprocessor(batch, False)
            img = data["inputs"]
            img = img[0][None] if isinstance(img, list) else img
            res = model.pipeline.forward(img, refine=False)
            s = pol.scores(res.base_logits, res.boxes, res.extras["pooled"], tuple(img.shape[-2:]))
            rows += [f"{names[i]},{n},{float(v):.6g}\n" for n, v in enumerate(s)]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"policy_scores_{est}_{args.dataset}.csv").write_text("name,win,score\n" + "".join(rows))
    print("windows", len(rows), "->", out)


def compare(csv_path, feat_dir, est_path):
    import csv
    import numpy as np
    import torch
    sys.path.insert(0, str(REPO / "estimator"))
    from train import load
    ck = torch.load(est_path, map_location="cpu")
    d = load([feat_dir], ("disagree_merged",))
    assert d["names"] == ck["scalar_names"], "scalar order differs"
    from grace.policies import GlobalThresholdPolicy
    pol = GlobalThresholdPolicy(est_path, 0.3)
    X = torch.tensor(np.concatenate([d["X"], d["E"]], 1))
    X = (X - ck["mu"].float()) / ck["sd"].float()
    with torch.no_grad():   # v1 single MLP or v2 ensemble, as grace/policies.py scores it
        off = (sum((net(X).squeeze(1) - m) / sd for net, (m, sd) in zip(pol.nets, pol.z)) / len(pol.nets)).numpy()
    offd = {k: v for k, v in zip(d["keys"], off)}
    live_ = [(r["name"], int(r["win"]), float(r["score"])) for r in csv.DictReader(open(csv_path))]
    a = np.array([s for _, _, s in live_]); b = np.array([offd[(n, w)] for n, w, _ in live_])
    from scipy.stats import spearmanr
    print(f"{len(a)} windows: max |live - offline| {np.abs(a - b).max():.4g}, "
          f"score spread (std) {b.std():.4g}, spearman {spearmanr(a, b).correlation:.5f}, "
          f"same side of the 30% threshold {np.mean((a > pol.threshold) == (b > pol.threshold)):.4f}")


if __name__ == "__main__":
    if "--compare" in sys.argv:
        i = sys.argv.index("--compare")
        compare(*sys.argv[i + 1:i + 4])
    else:
        live()
