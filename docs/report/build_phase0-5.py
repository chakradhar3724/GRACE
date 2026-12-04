#!/usr/bin/env python
"""Build docs/Phase0-5_Progress_Report.pdf from Phase0-5_Progress_Report.template.html.
Result tables and headline numbers are filled from results/phase5/summary.csv (analysis/phase5_plots.py),
then the page is printed with headless Chrome.

    python analysis/phase5_plots.py && python docs/report/build_phase0-5.py
"""
import csv
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FAM = {"grace_final": "GRACE final", "grace": "GRACE v1", "gentropy": "entropy", "grandom": "random",
       "grace_x": "GRACE v1, COCO estimator"}


def fam(r):
    spec = r["refine"]
    if spec in ("none", "all"):
        return spec
    k = spec.split(":")[0]
    if k == "grace" and spec.split(":")[1].endswith("_all"):
        return "grace_final"
    if k == "grace" and r["dataset"] == "ade20k" and spec.split(":")[1] == "coco":
        return "grace_x"
    return k


def rows():
    with open(REPO / "results/phase5/summary.csv") as f:
        R = list(csv.DictReader(f))
    for r in R:
        r["fam"] = fam(r)
        for k in ("rate", "mIoU", "share", "ms_mean", "speedup"):
            r[k] = float(r[k])
    return R


def table(R, ds):
    """Matched-budget table: for each nominal budget, GRACE final vs entropy vs random."""
    D = [r for r in R if r["dataset"] == ds]
    ref = {r["fam"]: r for r in D if r["fam"] in ("none", "all")}
    out = ['<table><tr><th>budget</th><th>policy</th><th class="n">windows refined</th><th class="n">mIoU</th>'
           '<th class="n">share of gain</th><th class="n">ms / image</th><th class="n">faster than refine-all</th></tr>']
    for name in ("none", "all"):
        r = ref[name]
        out.append(f'<tr class="ref"><td>–</td><td>refine {name}</td><td class="n">{r["rate"]:.0%}</td><td class="n">{r["mIoU"]:.2f}</td>'
                   f'<td class="n">{r["share"]:.2f}</td><td class="n">{r["ms_mean"]:.1f}</td><td class="n">{r["speedup"]:.2f}×</td></tr>')
    budgets = sorted({float(r["refine"].split(":")[-1]) for r in D if r["fam"] == "grace_final"})
    for b in budgets:
        first = True
        for f in ("grace_final", "grace", "gentropy", "grandom"):
            m = [r for r in D if r["fam"] == f and abs(float(r["refine"].split(":")[-1]) - b) < 1e-9]
            if not m:
                continue
            r = m[0]
            cls = ' class="best"' if f == "grace_final" else ""
            out.append(f'<tr{cls}><td>{f"{b:.0%}" if first else ""}</td><td>{FAM[f]}</td><td class="n">{r["rate"]:.1%}</td>'
                       f'<td class="n">{r["mIoU"]:.2f}</td><td class="n">{r["share"]:.2f}</td><td class="n">{r["ms_mean"]:.1f}</td>'
                       f'<td class="n">{r["speedup"]:.2f}×</td></tr>')
            first = False
    out.append("</table>")
    return "\n".join(out)


def pick(R, ds, b):
    return next(r for r in R if r["dataset"] == ds and r["fam"] == "grace_final"
                and abs(float(r["refine"].split(":")[-1]) - b) < 1e-9)


def main():
    R = rows()
    t = (HERE / "Phase0-5_Progress_Report.template.html").read_text()
    for ds, tag in (("coco_stuff", "COCO"), ("ade20k", "ADE")):
        t = t.replace(f"{{{{TABLE_{tag}}}}}", table(R, ds))
        for b in (0.3, 0.5, 0.7):
            r = pick(R, ds, b)
            k = f"{tag}{int(b * 100)}"
            t = (t.replace(f"{{{{{k}_SHARE}}}}", f"{r['share']:.0%}").replace(f"{{{{{k}_RATE}}}}", f"{r['rate']:.0%}")
                  .replace(f"{{{{{k}_MIOU}}}}", f"{r['mIoU']:.2f}").replace(f"{{{{{k}_SPEED}}}}", f"{r['speedup']:.1f}×")
                  .replace(f"{{{{{k}_MS}}}}", f"{r['ms_mean']:.0f}"))
    assert "{{" not in t, t[t.index("{{"):t.index("{{") + 40]
    html = HERE / "Phase0-5_Progress_Report.html"
    html.write_text(t)
    pdf = REPO / "docs/Phase0-5_Progress_Report.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    print(pdf, pdf.stat().st_size)


if __name__ == "__main__":
    main()
