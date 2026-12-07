#!/usr/bin/env python
"""Build docs/GRACE_Phase0-6_Full_Report.pdf from Phase0-6_Full_Report.template.html.

The template holds the front matter and the Phase 4/5 write-ups; the rest is assembled from the earlier reports so the
text exists in one place only:
  Phases 0-3 body and the Phase 0-3 mistakes table  <- Phase0-3_Complete_Report.html
  Phase 6a, 6c, 6d, 6e                              <- Phase6_Evaluation_Report.template.html
Numbers are filled from the result files by the Phase 5 and Phase 6 builders (results/phase5/summary.csv,
results/phase6/*.json). Printed with headless Chrome.

    python docs/report/build_phase0-6.py
"""
import importlib.util
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def phase03():
    t = (HERE / "Phase0-3_Complete_Report.html").read_text()
    body = between(t, '<h2 class="phase pb">Phase 0', "<!-- ================= COMMON")
    body = body.replace(' "—" = not run (optional, see "Open items").', ' "—" = not run.')
    # move Phase 1's row of example label maps up to the top of the section so it does not spill onto its own page
    grid = between(body, '<div class="grid">', "</div>") + "</div>"
    body = body.replace(grid, "", 1)
    anchor = '<h3>What was done, in detail</h3>'
    p1 = body.index("Phase 1 — Datasets")
    i = body.index(anchor, p1)
    body = body[:i] + grid + "\n" + body[i:]
    # this paragraph repeats item 3 of Phase 1's "What was done" list
    dup = between(body, "<p><b>Pascal Context, a forced change.</b>", "</p>") + "</p>"
    body = body.replace(dup, "", 1)
    mistakes = between(t, "<h2>Mistakes I made", "<h2>Important things")
    mistakes = mistakes[mistakes.index("<table>"):]          # drop its own heading and intro line
    return body, mistakes


def phase6():
    t = (HERE / "Phase6_Evaluation_Report.template.html").read_text()
    body = between(t, "<h2>6a", '<h2 class="pb">Honest limits')
    body = re.sub(r"<h3>", "<h4>", body).replace("</h3>", "</h4>")      # demote one level inside Phase 6
    body = re.sub(r"<h2[^>]*>", '<h3 class="big">', body).replace("</h2>", "</h3>")
    i = body.index('<h3 class="big">6c')
    return body[:i], body[i:]


def phase5_fill(m5):
    R = m5.rows()
    f = {}
    for ds, tag in (("coco_stuff", "COCO"), ("ade20k", "ADE")):
        f[f"TABLE_{tag}"] = m5.table(R, ds)
        for b in (0.3, 0.5, 0.7):
            r = m5.pick(R, ds, b)
            k = f"{tag}{int(b * 100)}"
            f.update({f"{k}_SHARE": f"{r['share']:.0%}", f"{k}_RATE": f"{r['rate']:.0%}", f"{k}_MIOU": f"{r['mIoU']:.2f}",
                      f"{k}_SPEED": f"{r['speedup']:.1f}×", f"{k}_MS": f"{r['ms_mean']:.0f}"})
    return f


def main():
    m5, m6 = module("b05", "build_phase0-5.py"), module("b6", "build_phase6.py")
    body03, mistakes = phase03()
    p6a, p6rest = phase6()
    t = (HERE / "Phase0-6_Full_Report.template.html").read_text()
    t = (t.replace("{{P03_BODY}}", body03).replace("{{MISTAKES_03}}", mistakes)
          .replace("{{P6_A}}", p6a).replace("{{P6_REST}}", p6rest))
    fill = {**m6.fills(), **phase5_fill(m5)}
    for k, v in fill.items():
        t = t.replace("{{" + k + "}}", v)
    assert "{{" not in t, t[t.index("{{"):t.index("{{") + 40]
    html = HERE / "Phase0-6_Full_Report.html"
    html.write_text(t)
    pdf = REPO / "docs/GRACE_Phase0-6_Full_Report.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    print(pdf, pdf.stat().st_size)


if __name__ == "__main__":
    main()
