#!/usr/bin/env python
"""Phase 7 follow-up: class-balanced target vs the deployed pixel target, real mIoU on the 8 benchmarks (gate).

New runs: results/phase7/runs/<ds>/cb_online_<b>/ (slurm/jobs/phase7_cb.txt); everything else is the Phase 6d run set
results/phase6/runs/ci. Same metric and paired image bootstrap as analysis/phase6d_ci.py: gain share interpolated at a
realised refine rate of 30 %.
Rule, fixed before the runs: adopt if the mean-over-datasets paired CI of class-balanced - pixel GRACE is above 0.
The follow-up was motivated by benchmark results (proxy_vs_miou.py) and must be described that way.

    python analysis/phase7_cb.py   ->  results/phase7/cb_summary.json
"""
import json
from pathlib import Path

import numpy as np
from phase6d_ci import BUD, DS, ci, miou, share_at

ROOT = Path(__file__).resolve().parents[1] / "results"
POL = {"class-balanced": (ROOT / "phase7/runs", "cb_online_"), "pixel (deployed)": (ROOT / "phase6/runs/ci", "online_"),
       "entropy per-image": (ROOT / "phase6/runs/ci", "ptentropy_"), "random": (ROOT / "phase6/runs/ci", "grandom_")}
BOOT = 1000


def read(d):
    return np.load(d / "perimage.npz"), json.loads((d / "metrics.json").read_text())


def main():
    rng = np.random.default_rng(0)
    out, dist, bdist = {"boot": BOOT, "datasets": {}}, {p: [] for p in POL}, {p: [] for p in POL}
    for ds in DS:
        ends = {k: read(ROOT / "phase6/runs/ci" / ds / k)[0] for k in ("none", "all")}
        names = ends["none"]["names"]
        N = len(names)
        W = np.vstack([np.ones(N), rng.multinomial(N, np.full(N, 1 / N), size=BOOT)]).astype(np.float64)
        d = {"mIoU@0.3": {}, "rate@0.3": {}, "share": {}, "boundary_share": {}, "minus": {}}
        S = {}
        for p, (root, pre) in POL.items():
            runs = [read(root / ds / f"{pre}{b}") for b in BUD]
            assert all((z["names"] == names).all() and not m.get("limit") for z, m in runs), (ds, p)
            rates = [m["refine_rate"] for _, m in runs]
            for key, i, u, store in (("share", "inter", "union", dist), ("boundary_share", "binter", "bunion", bdist)):
                m0, m1 = (miou(W, ends[k][i], ends[k][u]) for k in ("none", "all"))
                mr = [miou(W, z[i], z[u]) for z, _ in runs]
                sh = share_at(rates, m0, m1, mr)
                store[p].append(sh)
                d[key][p] = ci(sh[1:], sh[0])
                if key == "share":
                    S[p] = sh
                    d["mIoU@0.3"][p], d["rate@0.3"][p] = round(float(mr[2][0]), 2), round(rates[2], 3)
        d["minus"] = {p: ci(S["class-balanced"][1:] - v[1:], S["class-balanced"][0] - v[0]) for p, v in S.items() if p != "class-balanced"}
        out["datasets"][ds] = d
        print(f"{ds:12}", {p: v["point"] for p, v in d["share"].items()}, "| minus pixel", d["minus"]["pixel (deployed)"])
    out["mean"] = {}
    for key, store in (("share", dist), ("boundary_share", bdist)):
        M = {p: np.mean(v, 0) for p, v in store.items()}
        g = M["class-balanced"]
        out["mean"][key] = {p: ci(v[1:], v[0]) for p, v in M.items()}
        out["mean"][key + "_minus"] = {p: ci(g[1:] - v[1:], g[0] - v[0]) for p, v in M.items() if p != "class-balanced"}
    out["adopt"] = out["mean"]["share_minus"]["pixel (deployed)"]["lo"] > 0
    print(json.dumps({"mean": out["mean"], "adopt": out["adopt"]}, indent=1))
    (ROOT / "phase7/cb_summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
