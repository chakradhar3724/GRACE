#!/usr/bin/env python
"""Consolidated ablation tables for the thesis, plus the one ablation not run before:
window-level versus whole-image refinement decisions.

Everything is read from results already in the repo (no training, no GPU):
  results/phase4/models{,_nodis}/results.json   target / loss, scalars vs embeddings, baselines (proxy)
  results/phase4/transfer/results.json          feature groups (proxy, in-domain and COCO -> ADE20K)
  results/phase5/search_*.json                  model family and seed ensembles (proxy)
  results/phase5/{coco_curve,ade_extra}.json    training-set size (proxy)
  results/phase6/share_at_rate0.3.json          calibration and budget policy (real mIoU, 8 datasets)
  results/phase6/summary.json                   refiner target for the cascade (real mIoU)
New here: decision unit. The same window scores are used to refine (a) the top windows or (b) whole images
ranked by their mean window score; both are compared at an equal share of windows refined, on the held-out
oracle sets, with the proxy (share of the summed true per-window gain dcorrect).

    python analysis/ablations.py   ->  results/ablations.{json,md}
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
J = lambda p: json.load(open(R / p))
RATES = (0.1, 0.2, 0.3, 0.5)


# ---------------------------------------------------------------- decision unit (new)
def read_rows(windows_csv, scores_csv, col):
    gain = {}
    with open(windows_csv) as f:
        for r in csv.DictReader(f):
            gain[(r["name"], int(r["win"]))] = float(r["dcorrect"])
    rows = []
    with open(scores_csv) as f:
        for r in csv.DictReader(f):
            k = (r["name"], int(r["win"]))
            rows.append((k[0], float(r[col]), gain[k]))
    assert len(rows) == len(gain), (len(rows), len(gain))
    return rows


def curve(groups, tot_gain, n_win):
    """groups: list of (n_windows, gain) in refine order -> share of gain at each rate (linear interpolation)."""
    x = np.concatenate([[0], np.cumsum([g[0] for g in groups]) / n_win])
    y = np.concatenate([[0], np.cumsum([g[1] for g in groups]) / tot_gain])
    return {str(b): round(float(np.interp(b, x, y)), 4) for b in RATES}


def decision_unit(rows):
    tot, n = sum(r[2] for r in rows), len(rows)
    by_img = defaultdict(list)
    for name, s, g in rows:
        by_img[name].append((s, g))
    out = {}
    for label, key in (("estimator", 1), ("oracle", 2)):
        win = sorted(rows, key=lambda r: -r[key])
        out[f"window, {label}"] = curve([(1, r[2]) for r in win], tot, n)
        imgs = sorted(by_img.values(), key=lambda w: -np.mean([v[key - 1] for v in w]))
        out[f"whole image, {label}"] = curve([(len(w), sum(v[1] for v in w)) for w in imgs], tot, n)
    rng = np.random.default_rng(0)
    rnd = [r for r in rows]
    shares = []
    for _ in range(200):
        rng.shuffle(rnd)
        shares.append(curve([(1, r[2]) for r in rnd], tot, n))
    out["random"] = {b: round(float(np.mean([s[b] for s in shares])), 4) for b in shares[0]}
    out["_images"], out["_windows"] = len(by_img), n
    return out


# ---------------------------------------------------------------- tables from existing results
def p4(res, s, m):
    r = res[s][m]
    return r["spearman_dcorrect"], r["proxy_gain_share"]["0.3"]


def main():
    out = {}
    nodis = J("phase4/models_nodis/results.json")
    m4 = J("phase4/models/results.json")  # first Phase 4 models, all with disagree_merged
    out["target_loss"] = {}
    for name, key in (("GBT, regression (Huber on gain)", "gbt_reg_emb"), ("GBT, ranking (lambdarank)", "gbt_rank_emb"),
                      ("GBT, binary (gain > 0)", "gbt_bin_emb"), ("MLP, regression", "mlp_reg"),
                      ("MLP, ranking (RankNet)", "mlp_rank"), ("MLP, binary (BCE)", "mlp_bin"),
                      ("ConfidNet-style (predicts cheap-pass error)", "confidnet")):
        rho, sh = p4(m4, "oracle_coco", key)
        rho_a, sh_a = p4(m4, "oracle_ade", key)
        out["target_loss"][name] = {"coco rho": rho, "coco share@0.3": sh, "ade rho": rho_a, "ade share@0.3": sh_a}
    out["baselines_proxy"] = {k: {"coco rho": p4(m4, "oracle_coco", k)[0], "coco share@0.3": p4(m4, "oracle_coco", k)[1],
                                  "ade share@0.3": p4(m4, "oracle_ade", k)[1]}
                              for k in ("oracle", "random", "entropy", "low_margin")}

    tr = J("phase4/transfer/results.json")
    names = {"full": "all features (34 scalars + pooled CLIP + text embedding)", "no_text": "without text embedding",
             "no_pooled": "without pooled CLIP feature", "scalars": "34 scalars only",
             "scalars+imgz": "scalars, z-scored per image"}
    out["features"] = {}
    for k, v in tr.items():
        if k.count("/") != 1:
            continue
        src, feat = k.split("/")
        if src == "coco_only" and feat in names:
            out["features"][names[feat]] = {"coco rho": v["oracle_coco"]["rho"], "coco share@0.3": v["oracle_coco"]["share@0.3"],
                                            "ade rho": v["oracle_ade"]["rho"], "ade share@0.3": v["oracle_ade"]["share@0.3"]}
    out["model_family"] = {}
    for ds, f in (("coco (116k img)", "search_coco_all.json"), ("coco (19k img)", "search_coco_19k.json"), ("ade (19.2k img)", "search_ade.json")):
        s = J("phase5/" + f)
        for k, v in s.items():
            if isinstance(v, dict) and "share@0.3" in v:
                out["model_family"].setdefault(k, {})[ds] = {"rho": v["spearman"], "share@0.3": v["share@0.3"]}

    cc, ae = J("phase5/coco_curve.json"), J("phase5/ade_extra.json")
    out["data_size"] = {"coco": {n: {m: v[m]["share@0.3"] for m in ("mlp", "gbt") if m in v}
                                 for n, v in cc.items() if isinstance(v, dict) and "mlp" in v},
                        "ade": {n: {m: v[m]["share@0.3"] for m in ("mlp", "gbt") if m in v}
                                for n, v in ae["curve"].items()}}

    sh = J("phase6/share_at_rate0.3.json")
    out["calibration_policy"] = {mode: {k: v["mean"] for k, v in d.items()} for mode, d in sh.items()}

    rp = R / "phase4/models_nodis/scores_oracle_coco.csv"
    out["decision_unit"] = {
        "oracle_coco (COCO-Stuff, held out)": decision_unit(read_rows(R / "phase4/oracle_coco/windows.csv", rp, "gbt_reg_emb")),
        "oracle_ade (ADE20K, held out, out-of-fold ADE estimator)": decision_unit(
            read_rows(R / "phase4/oracle_ade/windows.csv", R / "phase4/transfer/oof_ade_only_full.csv", "score"))}

    json.dump(out, open(R / "ablations.json", "w"), indent=1)
    write_md(out)


def write_md(o):
    L = ["# GRACE ablations (generated by analysis/ablations.py)", "",
         "Proxy = share of the summed true per-window gain kept when refining 30 % of windows, on held-out images "
         "(oracle_coco: 1,000 COCO-Stuff train images; oracle_ade: 1,000 ADE20K train images). "
         "Real = share of the refine-all mIoU gain on full validation sets, mean over 8 benchmarks.", ""]

    def table(title, d, cols):
        L.extend([f"## {title}", "", "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"])
        for k, v in d.items():
            L.append(f"| {k} | " + " | ".join(f"{v[c]:.3f}" if isinstance(v.get(c), (int, float)) else "–" for c in cols) + " |")
        L.append("")

    table("1. Training target and loss (19k COCO-Stuff images, proxy)", o["target_loss"],
          ["coco rho", "coco share@0.3", "ade rho", "ade share@0.3"])
    table("2. Feature groups (GBT, trained on COCO-Stuff, proxy)", o["features"],
          ["coco rho", "coco share@0.3", "ade rho", "ade share@0.3"])
    fam = {k: {ds: v[ds]["share@0.3"] for ds in v} for k, v in o["model_family"].items()}
    table("3. Model family and seed ensembles (share@0.3, proxy)", fam, ["coco (19k img)", "coco (116k img)", "ade (19.2k img)"])
    ds = {f"{n} images": v for n, v in o["data_size"]["coco"].items()}
    table("4a. Training-set size, COCO-Stuff (share@0.3, proxy)", ds, ["mlp", "gbt"])
    ds = {f"{n} images": v for n, v in o["data_size"]["ade"].items()}
    table("4b. Training-set size, ADE20K (share@0.3, proxy)", ds, ["mlp", "gbt"])
    du = {}
    for s, d in o["decision_unit"].items():
        for k, v in d.items():
            if not k.startswith("_"):
                du[f"{s.split(' ')[0]}: {k}"] = v
    table("5. Decision unit: windows vs whole images (proxy, equal share of windows refined)", du, ["0.1", "0.2", "0.3", "0.5"])
    cp = {}
    for mode, d in o["calibration_policy"].items():
        for k, v in d.items():
            cp.setdefault(k, {})[mode] = v
    table("6. Calibration and budget policy (real mIoU, gain share at a realised 30 %, mean of 8)", cp, ["gate", "cascade"])
    open(R / "ablations.md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
