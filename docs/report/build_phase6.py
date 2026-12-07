#!/usr/bin/env python
"""Build docs/Phase6_Evaluation_Report.pdf from Phase6_Evaluation_Report.template.html.
Tables and headline numbers are filled from the Phase 6 result files, then the page is printed with headless Chrome:
  results/phase6/share_at_rate0.3.json (analysis/phase6c_share.py)   results/phase6/ci_summary.json (phase6d_ci.py)
  results/phase6/flops.json (phase6d_flops.py)   results/phase6/dinoiser.json (phase6e_dinoiser.py)
  results/phase6/summary.csv (phase6_plots.py, latency)

    python docs/report/build_phase6.py
"""
import csv
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES = REPO / "results/phase6"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DS = ["voc21", "voc20", "context60", "context59", "coco_stuff", "coco_object", "ade20k", "cityscapes"]
NAME = {"voc21": "VOC21", "voc20": "VOC20", "context60": "Ctx60", "context59": "Ctx59", "coco_stuff": "COCO-Stuff",
        "coco_object": "COCO-Obj", "ade20k": "ADE20K", "cityscapes": "Cityscapes"}
POL = ["GRACE online", "GRACE transductive", "GRACE per-image", "entropy per-image", "entropy global (transd.)",
       "random"]


def load(name):
    return json.loads((RES / name).read_text())


def head(first):
    return f"<tr><th>{first}</th>" + "".join(f'<th class="n">{NAME[d]}</th>' for d in DS) + '<th class="n">mean</th></tr>'


def share_table(sh, setup):
    out = ["<table>", head("policy (share of gain at 30% of windows)")]
    rows = {p: v for p, v in sh[setup].items()}
    for p in POL:
        if p not in rows:
            continue
        v = rows[p]
        col = [v["per_dataset"][d] for d in DS]
        best = [max(rows[q]["per_dataset"][d] for q in rows) for d in DS]
        cls = ' class="best"' if p == "GRACE online" else (' class="ref"' if p == "random" else "")
        cells = "".join(f'<td class="n">{"<u>" if abs(x - b) < 1e-9 else ""}{x:.2f}{"</u>" if abs(x - b) < 1e-9 else ""}</td>'
                        for x, b in zip(col, best))
        out.append(f"<tr{cls}><td>{p}</td>{cells}<td class=\"n\"><b>{v['mean']:.3f}</b></td></tr>")
    out.append("</table>")
    return "\n".join(out)


def fmt_ci(v, digits=3, sign=True):
    s = "+" if sign else ""
    return f"{v['point']:{s}.{digits}f} <span class=\"small\">[{v['lo']:{s}.{digits}f}, {v['hi']:{s}.{digits}f}]</span>"


def verdict(v):
    if v["lo"] > 0:
        return '<span class="ok">better</span>'
    if v["hi"] < 0:
        return '<span class="bad">worse</span>'
    return '<span class="warn">tie</span>'


def ci_table(c):
    out = ['<table><tr><th>dataset</th><th class="n">gate: GRACE − entropy per-image</th><th></th>'
           '<th class="n">cascade: GRACE − entropy per-image</th><th></th>'
           '<th class="n">gate: GRACE − random</th><th class="n">cascade: GRACE − random</th></tr>']
    key_e, key_r = "GRACE online - entropy per-image", "GRACE online - random"
    for d in DS:
        p = c["datasets"][d]["paired"]
        out.append(f"<tr><td>{NAME[d]}</td><td class=\"n\">{fmt_ci(p['gate'][key_e])}</td><td>{verdict(p['gate'][key_e])}</td>"
                   f"<td class=\"n\">{fmt_ci(p['cascade'][key_e])}</td><td>{verdict(p['cascade'][key_e])}</td>"
                   f"<td class=\"n\">{fmt_ci(p['gate'][key_r])}</td><td class=\"n\">{fmt_ci(p['cascade'][key_r])}</td></tr>")
    m = c["mean_over_datasets"]
    out.append(f"<tr class=\"best\"><td>mean of 8</td><td class=\"n\">{fmt_ci(m['gate']['paired'][key_e])}</td>"
               f"<td>{verdict(m['gate']['paired'][key_e])}</td><td class=\"n\">{fmt_ci(m['cascade']['paired'][key_e])}</td>"
               f"<td>{verdict(m['cascade']['paired'][key_e])}</td><td class=\"n\">{fmt_ci(m['gate']['paired'][key_r])}</td>"
               f"<td class=\"n\">{fmt_ci(m['cascade']['paired'][key_r])}</td></tr></table>")
    return "\n".join(out)


def boundary_table(c):
    out = ['<table><tr><th>mean of 8 datasets, at 30% of windows</th><th class="n">gate: mIoU share</th>'
           '<th class="n">gate: boundary share</th><th class="n">cascade: mIoU share</th>'
           '<th class="n">cascade: boundary share</th></tr>']
    m = c["mean_over_datasets"]
    for p in ("GRACE online", "entropy per-image", "random"):
        cls = ' class="best"' if p == "GRACE online" else ""
        out.append(f"<tr{cls}><td>{p}</td>" + "".join(
            f"<td class=\"n\">{fmt_ci(m[s][k][p], sign=False)}</td>"
            for s in ("gate", "cascade") for k in ("share@0.3", "boundary_share@0.3")) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def cost_table(fl, ms):
    out = ['<table><tr><th>GFLOPs per image (ms on V100)</th>' + "".join(f'<th class="n">{NAME[d]}</th>' for d in DS)
           + "</tr>"]
    rows = (("cheap head (refine none)", "cheap_head", "none"), ("uniform DINO B/16", "uniform_B16", "b16all"),
            ("GRACE gate B/8 @30%", "gate_B8@0.3", "online_0.3"), ("GRACE cascade @30%", "cascade@0.3", "cascade_online_0.3"),
            ("uniform DINO B/8 (ProxyCLIP)", "uniform_B8", "all"))
    for lab, k, run in rows:
        cls = ' class="best"' if "GRACE" in lab else ""
        cells = []
        for d in DS:
            t = ms.get((d, run))
            cells.append(f'<td class="n">{fl[d][k]:.0f}{f" <span class=small>({t:.0f})</span>" if t else ""}</td>')
        out.append(f"<tr{cls}><td>{lab}</td>{''.join(cells)}</tr>")
    out.append('<tr class="ref"><td>gate @30% / B/8</td>' + "".join(f'<td class="n">{fl[d]["gate@0.3 / B8"]:.2f}</td>' for d in DS) + "</tr>")
    out.append('<tr class="ref"><td>cascade @30% / B/8</td>' + "".join(f'<td class="n">{fl[d]["cascade@0.3 / B8"]:.2f}</td>' for d in DS) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def dino_table(dn):
    labs = ["uniform B/16", "gate @30%", "cascade @30%", "uniform B/8"]
    out = ['<table><tr><th>mIoU (GFLOPs)</th><th class="n">CLIP-DINOiser (paper)</th>'
           + "".join(f'<th class="n">{l}</th>' for l in labs) + '<th class="n">cascade − DINOiser, 95% CI</th><th></th></tr>']
    for d in DS:
        x = dn["datasets"][d]
        cd, g = x["clipdinoiser"], x["grace"]
        best = max([cd["mIoU"]] + [g[l]["mIoU"] for l in labs])
        b = lambda v: f"<b>{v:.1f}</b>" if abs(v - best) < 1e-9 else f"{v:.1f}"
        diff = g["cascade @30%"]["mIoU_minus_dinoiser"]
        out.append(f"<tr><td>{NAME[d]}</td><td class=\"n\">{b(cd['mIoU'])} ({cd['gflops']:.0f}) "
                   f"<span class=small>[{cd['paper_mIoU']}]</span></td>"
                   + "".join(f"<td class=\"n\">{b(g[l]['mIoU'])} <span class=small>({g[l]['gflops']:.0f})</span></td>" for l in labs)
                   + f"<td class=\"n\">{fmt_ci(diff, 1)}</td><td>{verdict(diff)}</td></tr>")
    m = dn["mean_mIoU"]
    out.append(f"<tr class=\"best\"><td>mean of 8</td><td class=\"n\">{m['clipdinoiser']:.1f}</td>"
               + "".join(f"<td class=\"n\">{m[l]:.1f}</td>" for l in labs) + "<td></td><td></td></tr></table>")
    return "\n".join(out)


def fills():
    """Placeholder -> HTML for every {{...}} used by the Phase 6 template (also used by build_phase0-6.py)."""
    sh, c, fl, dn = load("share_at_rate0.3.json"), load("ci_summary.json"), load("flops.json"), load("dinoiser.json")
    # stride-112 latency only (the s224 family re-runs B/16-all at stride 224); B/16-all at stride 112 is logged
    # either as cascade/b16all or as the uniform-refiner run all_dino_vitb16
    ms = {(r["dataset"], r["run"]): float(r["ms"]) for r in csv.DictReader(open(RES / "summary.csv"))
          if r["ms"] and r["family"] != "s224"}
    for d in DS:
        if (d, "b16all") not in ms and (d, "all_dino_vitb16") in ms:
            ms[(d, "b16all")] = ms[(d, "all_dino_vitb16")]
    m = c["mean_over_datasets"]
    e, r = "GRACE online - entropy per-image", "GRACE online - random"
    fill = {
        "TABLE_SHARE_GATE": share_table(sh, "gate"), "TABLE_SHARE_CASCADE": share_table(sh, "cascade"),
        "TABLE_CI": ci_table(c), "TABLE_BOUNDARY": boundary_table(c), "TABLE_COST": cost_table(fl, ms),
        "TABLE_DINO": dino_table(dn),
        "GATE_SHARE": f"{sh['gate']['GRACE online']['mean']:.0%}",
        "CASC_SHARE": f"{sh['cascade']['GRACE online']['mean']:.0%}",
        "GATE_ENT": f"{sh['gate']['entropy per-image']['mean']:.0%}",
        "GATE_RAND": f"{sh['gate']['random']['mean']:.0%}",
        "GATE_DE": f"+{m['gate']['paired'][e]['point']:.3f}",
        "GATE_DE_CI": f"[{m['gate']['paired'][e]['lo']:.3f}, {m['gate']['paired'][e]['hi']:.3f}]",
        "CASC_DE": f"+{m['cascade']['paired'][e]['point']:.3f}",
        "CASC_DE_CI": f"[{m['cascade']['paired'][e]['lo']:.3f}, {m['cascade']['paired'][e]['hi']:.3f}]",
        "GATE_DR": f"+{m['gate']['paired'][r]['point']:.3f}",
        "GATE_FLOP_RATIO": f"{fl['voc21']['gate@0.3 / B8']:.2f}",
        "CASC_FLOP_RATIO": f"{fl['voc21']['cascade@0.3 / B8']:.2f}",
        "BSHARE_G": f"{m['gate']['boundary_share@0.3']['GRACE online']['point']:.2f}",
        "BSHARE_E": f"{m['gate']['boundary_share@0.3']['entropy per-image']['point']:.2f}",
        "BSHARE_R": f"{m['gate']['boundary_share@0.3']['random']['point']:.2f}",
        "DINO_MEAN": f"{dn['mean_mIoU']['clipdinoiser']:.1f}",
        "CASC_MEAN": f"{dn['mean_mIoU']['cascade @30%']:.1f}",
    }
    return fill


def main():
    fill = fills()
    t = (HERE / "Phase6_Evaluation_Report.template.html").read_text()
    for k, v in fill.items():
        t = t.replace("{{" + k + "}}", v)
    assert "{{" not in t, t[t.index("{{"):t.index("{{") + 40]
    html = HERE / "Phase6_Evaluation_Report.html"
    html.write_text(t)
    pdf = REPO / "docs/Phase6_Evaluation_Report.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    print(pdf, pdf.stat().st_size)


if __name__ == "__main__":
    main()
