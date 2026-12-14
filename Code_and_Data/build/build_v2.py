"""Assemble the consolidated manuscript: citations -> author-year, CSV tables, reference list, pandoc -> docx, table styling."""
import re, json, subprocess, pathlib, collections, sys
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = pathlib.Path(__file__).resolve().parent
RES = pathlib.Path("/home/claude/results")
CACHE = pathlib.Path("/root/claude-science-work/claude-042486f3/.cache")
B = json.load(open(CACHE / "biblio.json"))

# --- name fixes for Crossref quirks (full name stored in the family field) ---
for d, r in B.items():
    fixed = []
    for fam, giv in r["authors"]:
        if not giv and " " in fam.strip():          # Crossref stored "Given Family" in the family field
            parts = fam.split(); fam, giv = parts[-1], " ".join(parts[:-1])
        fixed.append((fam, giv))
    r["authors"] = fixed
    r["title"] = re.sub(r"\s+", " ", r["title"]).strip().rstrip(".")
# recompute in-text labels after name fixes
grp = collections.defaultdict(list)
def lab(r):
    a = r["authors"]
    s = a[0][0] if len(a) == 1 else f"{a[0][0]} and {a[1][0]}" if len(a) == 2 else f"{a[0][0]} et al."
    return s, r["year"]
for d, r in B.items(): grp[lab(r)].append(d)
for (s, y), ds in grp.items():
    ds.sort(key=lambda d: B[d]["title"].lower())
    for i, d in enumerate(ds): B[d]["cite"] = f"{s}, {y}{'abcdefgh'[i] if len(ds) > 1 else ''}"

def initials(given):
    out = []
    for part in given.replace(".", " ").split():
        sub = [p for p in part.split("-") if p]
        out.append("-".join(p[0] + "." for p in sub))
    return " ".join(out)

def md_esc(s):
    return s.replace("*", "\\*").replace("_", "\\_")

def ref_entry(r):
    au = r["authors"]
    names = [f"{f}, {initials(g)}".strip().rstrip(",") if g else f for f, g in au]
    if len(names) > 30:
        names = names[:20]; tail = ", et al."
    else:
        tail = ""
    if len(names) == 1: s = names[0]
    elif len(names) == 2 and not tail: s = f"{names[0]}, and {names[1]}"
    else: s = ", ".join(names[:-1]) + (", " + names[-1] if tail else f", and {names[-1]}")
    s += tail
    yr = r["cite"].split(", ")[-1]
    vol = r["volume"]; iss = f"({r['issue']})" if r.get("issue") else ""
    pg = str(r["page"]).replace("-", "–")
    return f"{md_esc(s)} ({yr}). {md_esc(r['title'])}. *{md_esc(r['journal'])}* {vol}{iss}, {pg}. doi: {r['doi']}"

parts = ["p1_front_intro_related.md", "p2_methods.md", "p3_results.md", "p4_discussion.md"]
src = "\n\n".join((HERE / p).read_text(encoding="utf-8") for p in parts)
lt = (HERE / "lit_tables.md").read_text(encoding="utf-8")
for blk in lt.split("@@")[1:]:
    key, body = blk.split("\n", 1)
    src = src.replace("{{" + key.strip() + "}}", body.strip())

CAP = {
 5: ("Table01_simulation_settings.csv", "Simulation and benchmarking settings.", "Table 5 lists the numerical integrator, noise and actuator limits, and the Monte Carlo and planning designs; every controller and planner was evaluated under the same settings and random draws."),
 6: ("Table02_UR5_DH.csv", "UR5 Denavit–Hartenberg parameters and sampled joint ranges.", "In Table 6, the restricted ranges of joints 2, 3 and 5 keep all samples on one shoulder–elbow–wrist branch, so that each pose has a single target configuration."),
 7: ("Table03_arm_parameters.csv", "Two-link arm parameters and nominal-model mismatch.", "As Table 7 shows, payload and friction act on the plant but are absent from the nominal model, which also carries ±10 % mass and inertia errors."),
 8: ("Table04_ml_hyperparameters.csv", "Settings of the learning and optimization components.", "All models in Table 8 were implemented with scikit-learn and NumPy; online inference of the MLP and GP residual models used vectorized NumPy code extracted from the fitted models."),
 9: ("Table05_ik_results.csv", "Inverse-kinematics performance on 500 held-out poses.", "In Table 9, success requires a position error below 0.1 mm and an orientation error below 10⁻³ rad, and the single-thread times include MLP inference for the hybrid solver."),
 10: ("Table06_residual_models.csv", "Accuracy of the residual-torque models.", "R² and RMSE in Table 10 refer to the residual torque of Eq. (8) on 2000 held-out samples; coverage is the share of held-out values inside the GP's nominal 95 % predictive interval."),
 11: ("Table07_tracking_montecarlo.csv", "Tracking performance over 30 paired trials.", "Table 11 reports median [inter-quartile range] values computed after the first second of each 10 s trial; the last column gives the RMSE reduction relative to plain CTC."),
 12: ("Table08_statistics.csv", "Pairwise statistical comparison of tracking RMSE.", "The p-values in Table 12 are two-sided Wilcoxon signed-rank values with Holm correction (n = 30 paired trials), and the intervals are 95 % paired-bootstrap intervals of Cliff's δ."),
 13: ("Table09_robustness_grid.csv", "Controller robustness over the payload–speed grid.", "Table 13 covers the 35-point grid of payloads (0–3 kg) and speed scales (0.5–1.5); its fifth column gives the RMSE at the 1.5 kg training payload and nominal speed, and its last column the ratio of worst to best grid RMSE."),
 14: ("Table10_planning.csv", "Motion-planning results on 60 problems.", "Table 14 reports median [inter-quartile range] values where applicable; path length is normalized by the oracle PRM, and RRT stops at its first solution whereas RRT\\* and LS-RRT\\* run 1500 iterations."),
 15: ("Table11_gain_optimisation.csv", "Comparison of PID-gain optimizers.", "In Table 15, lower J is better (hand-tuned gains: J = 1.3), and the last column gives two-sided Mann–Whitney p-values against Bayesian optimization."),
 16: ("Table12_computation.csv", "Computational cost of each module.", "Latencies in Table 16 are single-thread medians in Python; budget use compares each median with the real-time period assumed for the module, and the last column gives the one-off training time."),
}
def md_table(df):
    df = df.fillna("—").astype(str)
    esc = lambda v: v.replace("|", "\\|").replace("*", "\\*")
    cols = [c.strip().replace("_", " ") for c in df.columns]
    L = ["| " + " | ".join(esc(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    L += ["| " + " | ".join(esc(v) for v in r.values) + " |" for _, r in df.iterrows()]
    return "\n".join(L)
for n, (fn, cap, detail) in CAP.items():
    df = pd.read_csv(RES / "tables" / fn)
    df = df.replace({"Tracking (Section 5.3)": "Tracking (Section 4.3)", "Planning (Section 5.5)": "Planning (Section 4.5)"})
    src = src.replace("{{T%d}}" % n, f"{detail}\n\nTable: **Table {n}.** {cap}\n\n" + md_table(df))
src = src.replace("FIG_LIT", "figures_v2/Fig00_literature_landscape.jpg")
assert "{{T" not in src and "{{LT" not in src, re.findall(r"\{\{[TL][^}]*\}\}", src)

# --- citations ---
cnt = collections.Counter(); problems = []
def rep(m):
    ds = [d.strip().lower() for d in m.group(1).split(";")]
    if len(ds) > 2: problems.append(m.group(0))
    for d in ds: cnt[d] += 1
    return "(" + "; ".join(B[d]["cite"] for d in ds) + ")"
src = re.sub(r"\{\{c:([^}]+)\}\}", rep, src)
unc = [d for d in B if cnt[d] == 0]
if problems or unc: print("PROBLEMS", problems, unc); sys.exit(1)
# narrative "Nguyen-Tuong and Peters (Nguyen-Tuong and Peters, 2011)" -> textual form
src = src.replace("Following the model-learning view of Nguyen-Tuong and Peters (Nguyen-Tuong and Peters, 2011)", "Following the model-learning view of Nguyen-Tuong and Peters (2011)")
src = src.replace("common-language effect size of Vargha and Delaney (Vargha and Delaney, 2000)", "common-language effect size of Vargha and Delaney (2000)")

refs = sorted(B.values(), key=lambda r: (r["authors"][0][0].lower(), r["cite"]))
src += "\n\n# References\n\n" + "\n\n".join(ref_entry(r) for r in refs) + "\n"
(HERE / "_assembled.md").write_text(src, encoding="utf-8")
json.dump({d: {"cite": B[d]["cite"], "count": cnt[d], "entry": ref_entry(B[d])} for d in B}, open(HERE / "_ref_report.json", "w"), ensure_ascii=False, indent=0)

out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "Manuscript_ML_Robot_Control_Planning.docx"
ref = pathlib.Path("/home/claude/results/build/reference.docx")
subprocess.run(["pandoc", str(HERE / "_assembled.md"), "-o", str(out), "--reference-doc", str(ref), "--resource-path", str(RES)], check=True)

d = Document(out)
def set_border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr(); b = tcPr.find(qn("w:tcBorders"))
    if b is None: b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, (val, sz) in kw.items():
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), val); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "000000"); b.append(e)
for t in d.tables:
    tblPr = t._tbl.tblPr
    for el in tblPr.findall(qn("w:tblBorders")): tblPr.remove(el)
    n = len(t.rows)
    for i, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr(); trPr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            h = OxmlElement("w:tblHeader"); trPr.append(h)
        for cell in row.cells:
            kw = {}
            if i == 0: kw.update(top=("single", 12), bottom=("single", 6))
            if i == n - 1: kw.update(bottom=("single", 12))
            if kw: set_border(cell, **kw)
            for p in cell.paragraphs:
                pf = p.paragraph_format; pf.line_spacing = 1.0; pf.space_after = Pt(1); pf.space_before = Pt(1); pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.size = Pt(8.5); r.font.name = "Times New Roman"
                    if i == 0: r.font.bold = True
for p in d.paragraphs:
    if p.style.name == "Table Caption": p.paragraph_format.keep_with_next = True
    if p.text.startswith("**") is False and p.style.name in ("Body Text", "First Paragraph") and len(p.text) < 400 and p.text[:1].isupper() is False:
        pass
from docx.enum.table import WD_TABLE_ALIGNMENT
for t in d.tables:
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    for el in tblPr.findall(qn("w:tblW")): tblPr.remove(el)
    w = OxmlElement("w:tblW"); w.set(qn("w:w"), "5000"); w.set(qn("w:type"), "pct"); tblPr.append(w)
    for el in tblPr.findall(qn("w:tblLayout")): tblPr.remove(el)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "autofit"); tblPr.append(lay)
front = True
for p in d.paragraphs:
    if p.style.name.startswith("Heading") and p.text.strip() == "Abstract": front = False
    has_img = bool(p._p.findall(".//" + qn("w:drawing")))
    if has_img or p.style.name in ("Captioned Figure",):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    elif p.style.name in ("Image Caption", "Table Caption", "Caption"):
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif front and p.style.name not in ("Title",):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
for s in d.sections:
    s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2.2)
d.save(out)
words = subprocess.run(["pandoc", str(out), "-t", "plain"], capture_output=True, text=True).stdout
body = words.split("\nReferences\n")[0]
print("written", out, "| words total", len(words.split()), "| words before references", len(body.split()), "| refs", len(refs), "| citations", sum(cnt.values()))
