"""CPU test: estimator/features.py (vectorised) == estimator/features_ref.py (the code the Phase 4
training data was made with), on random windows. Same numbers up to float rounding.
    python -m pytest tests/test_features.py -q
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estimator import features as FN, features_ref as FR  # noqa: E402

CASES = [  # C classes, Q queries, image size, boxes (y1, y2, x1, x2)
    (171, 182, (336, 560), [(0, 336, 0, 336), (0, 336, 112, 448), (0, 336, 224, 560)]),
    (150, 150, (300, 336), [(0, 300, 0, 336)]),
    (20, 25, (336, 448), [(0, 336, 0, 336), (0, 336, 112, 448), (0, 336, 100, 436)]),
]


@pytest.mark.parametrize("C,Q,HW,boxes", CASES)
def test_fast_equals_reference(C, Q, HW, boxes):
    torch.manual_seed(0)
    H, W = HW
    N = len(boxes)
    qi = torch.cat([torch.arange(C), torch.randint(0, C, (Q - C,))]).sort().values
    base = (torch.randn(N, Q, 21, 21) * 0.05).half()
    pooled = F.normalize(torch.randn(N, 512), dim=1)
    text = F.normalize(torch.randn(Q, 512), dim=1)
    s, cnt = torch.zeros(Q, H, W), torch.zeros(1, H, W)
    for n, (a, b, c, d) in enumerate(boxes):
        s[:, a:b, c:d] += F.interpolate(base[n:n + 1].float(), size=(b - a, d - c), mode="bilinear")[0]
        cnt[:, a:b, c:d] += 1
    merged = s / cnt
    p = (merged * 40).softmax(0)
    marg = torch.stack([p[qi == c].max(0).values for c in range(C)]).argmax(0)

    ref, eref = FR.window_features(base, pooled, text, qi, boxes, H, W, 40.0, marg)
    new, enew = FN.window_features(base, pooled, text, qi, boxes, H, W, 40.0, merged=merged)
    assert list(new) == FN.SCALAR_NAMES == FR.SCALAR_NAMES
    for k in ref:
        assert torch.allclose(ref[k], new[k], atol=1e-6), (k, (ref[k] - new[k]).abs().max())
    assert torch.equal(eref, enew)
    # default (no merged map): disagree_merged is 0, everything else unchanged
    off, _ = FN.window_features(base, pooled, text, qi, boxes, H, W, 40.0)
    assert torch.all(off["disagree_merged"] == 0)
    assert all(torch.equal(off[k], new[k]) for k in new if k != "disagree_merged")
