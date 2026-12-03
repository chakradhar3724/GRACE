# tests/

`test_equivalence.py` checks `grace/` against the OFFICIAL ProxyCLIP and NACLIP code on CPU with
small random ViTs (no downloads): trunk + each head, `refine=all` vs ProxyCLIP's own
`forward_slide` source, mask routing, batching, policies, and that `refine=none` never calls the VFM.

```bash
pip install pytest einops ftfy regex openpyxl "setuptools<70"   # no mmseg needed
python -m pytest tests/ -q              # uses baselines/ checkouts, or BASELINES=/path
```

12 tests, all at 1e-5 tolerance. Run them after any change to `grace/`.
The GPU checks with real weights are in `eval/mask_check.py`.
