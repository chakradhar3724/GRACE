#!/usr/bin/env python
"""Collect Phase 2 outputs into one table (task b08).

Reads $PROJ/outputs/phase2/<method>/<dataset>/metrics.json, configs/published.yaml and
$PROJ/results/phase2/cost_*.json; writes results/phase2/phase2_table.md and .csv.

    python eval/collect_results.py
"""
import argparse
import csv
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ORDER = ["voc21", "voc20", "context60", "context59", "coco_stuff", "coco_object", "ade20k", "cityscapes"]


def load_published(path):
    pub, method = {}, None
    if not path.exists():
        return pub
    for line in path.read_text().splitlines():      # tiny parser: avoids a yaml dependency
        s = line.split("#")[0].rstrip()
        if not s.strip():
            continue
        if not line.startswith(" "):
            method = s.rstrip(":").strip()
            pub[method] = {}
        else:
            k, v = [x.strip() for x in s.split(":", 1)]
            pub[method][k] = None if v in ("", "null") else float(v)
    return pub


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=os.path.join(os.environ.get("PROJ", "."), "outputs", "phase2"))
    ap.add_argument("--results", default=os.path.join(os.environ.get("PROJ", "."), "results", "phase2"))
    args = ap.parse_args()
    pub = load_published(REPO / "configs" / "published.yaml")

    runs = {}
    for f in sorted(Path(args.outputs).glob("*/*/metrics.json")):
        r = json.loads(f.read_text())
        if r.get("limit"):
            continue                      # debug runs on a subset are not reported
        runs.setdefault(r["method"], {})[r["dataset"]] = r
    datasets = [d for d in ORDER if any(d in v for v in runs.values())]

    rows = []
    for method, by_ds in sorted(runs.items()):
        base = method.split("_")[0]
        row = {"method": method}
        for d in datasets:
            r = by_ds.get(d)
            miou = r["metrics"].get("mIoU") if r else None
            p = pub.get(base, {}).get(d)
            row[d] = miou
            row[f"{d}_published"] = p
            row[f"{d}_delta"] = None if miou is None or p is None else miou - p
            if r and r.get("refine_rate") is not None:
                row[f"{d}_refine_rate"] = r["refine_rate"]
        rows.append(row)

    lines = ["# Phase 2 results", "", "## mIoU (reproduced / published / delta)", "",
             "| Method | " + " | ".join(datasets) + " |", "|---|" + "---|" * len(datasets)]
    flags = []
    for row in rows:
        cells = []
        for d in datasets:
            m, p, dl = row[d], row[f"{d}_published"], row[f"{d}_delta"]
            cells.append(f"{fmt(m)} / {fmt(p)} / {fmt(dl, 2) if dl is not None else '-'}")
            if dl is not None and abs(dl) > 1.0:
                flags.append(f"{row['method']} on {d}: {dl:+.2f} vs published, investigate (b04)")
        lines.append(f"| {row['method']} | " + " | ".join(cells) + " |")

    # mask checks from the eval runs (grace_all vs proxyclip)
    lines += ["", "## Shared pipeline vs official", ""]
    for d in datasets:
        g, o = runs.get("grace_all", {}).get(d), runs.get("proxyclip", {}).get(d)
        if g and o:
            diff = g["metrics"]["mIoU"] - o["metrics"]["mIoU"]
            ok = "OK" if abs(diff) <= 0.1 else "CHECK"
            lines.append(f"- {d}: grace refine=all {g['metrics']['mIoU']:.2f} vs ProxyCLIP {o['metrics']['mIoU']:.2f} "
                         f"({diff:+.2f}) {ok}")
        n, nc = runs.get("grace_none", {}).get(d), runs.get("naclip", {}).get(d)
        if n and nc:
            lines.append(f"- {d}: grace refine=none {n['metrics']['mIoU']:.2f} vs NACLIP official "
                         f"{nc['metrics']['mIoU']:.2f} ({n['metrics']['mIoU'] - nc['metrics']['mIoU']:+.2f}); "
                         "a gap is expected (different protocol), explain it")

    costs = sorted(Path(args.results).glob("cost_*.json"))
    if costs:
        lines += ["", "## Cost per image (fvcore-convention GFLOPs, median ms)", "",
                  "| Setting | GPU | windows | trunk | base | vfm | proxy | refine none | refine all | official ProxyCLIP | max saving (GFLOPs) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for f in costs:
            c = json.loads(f.read_text())
            comp, e = c["components"], c["end_to_end"]
            cell = lambda x: f"{fmt(x.get('gflops'))} / {x['ms_median']:.1f}ms"
            lines.append(f"| {f.stem[5:]} | {c['gpu']} | {c['windows']} | {cell(comp['trunk'])} | {cell(comp['base'])} | "
                         f"{cell(comp['vfm'])} | {cell(comp['proxy'])} | {cell(e['grace_refine_none'])} | "
                         f"{cell(e['grace_refine_all'])} | {cell(e['proxyclip_official_forward_slide'])} | "
                         f"{fmt(c.get('max_saving_fraction_gflops'), 3)} |")
    if flags:
        lines += ["", "## Gaps to investigate", ""] + [f"- {x}" for x in flags]

    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase2_table.md").write_text("\n".join(lines) + "\n")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "method", k))
    with open(out / "phase2_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))
    print("->", out / "phase2_table.md")


if __name__ == "__main__":
    main()
