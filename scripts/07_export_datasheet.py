"""Export the complete data pack: one Excel workbook (data/ML_Robot_Datasheet.xlsx) and one CSV per sheet (data/csv/).
Every value comes from the raw result files in data/raw (or ROBOTML_RAW) and the result tables in build/tables."""
import sys, pathlib, json, pickle, re
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from robotml.config import RAW, BUILD
import numpy as np, pandas as pd

L = lambda n: pickle.load(open(RAW / n, "rb"))
ik, rs, mc, grid, pl, bo, st = (L(f"{n}.pkl") for n in ["ik_res", "resid", "mc", "grid", "plan", "bo", "stats"])
B = json.load(open(RAW / "biblio.json"))
def _fix(a):   # Crossref sometimes stores the full name in the family field with an empty given name
    fam, giv = a[0] or "", (a[1] if len(a) > 1 else "") or ""
    if not giv and " " in fam.strip(): giv, fam = fam.strip().rsplit(" ", 1)
    return fam, giv
for _r in B.values(): _r["authors"] = [list(_fix(a)) for a in _r["authors"]]
ver = {r["doi"]: r for r in json.load(open(RAW / "ref_reverify.json"))}
S = {}

# ---------------- inverse kinematics ----------------
S["IK_learning_curve"] = pd.DataFrame(ik["ik_lc"]).rename(columns={"n": "training_poses", "median_pos_mm": "median_position_error_mm",
    "mean_pos_mm": "mean_position_error_mm", "p90_pos_mm": "p90_position_error_mm", "train_s": "training_time_s", "epochs": "epochs"})
S["IK_training_history"] = pd.DataFrame({"epoch": np.arange(1, len(ik["loss"]) + 1), "training_loss": ik["loss"], "validation_R2": ik["val"]})
rows = []
for m, r in ik["res"].items():
    for j in range(len(r["pos"])):
        rows.append(dict(pose_id=j + 1, method=m, position_error_mm=r["pos"][j] * 1e3, orientation_error_deg=np.degrees(r["ori"][j]),
                         dls_iterations=r["it"][j], success=bool(r["ok"][j]), solve_time_ms=r["ms"][j]))
S["IK_per_pose"] = pd.DataFrame(rows)

# ---------------- residual dynamics ----------------
S["Residual_heldout"] = pd.DataFrame({"sample_id": np.arange(1, len(rs["Rh"]) + 1),
    "measured_residual_j1_Nm": rs["Rh"][:, 0], "measured_residual_j2_Nm": rs["Rh"][:, 1],
    "MLP_pred_j1_Nm": rs["ml_mu"][:, 0], "MLP_pred_j2_Nm": rs["ml_mu"][:, 1],
    "GP_mean_j1_Nm": rs["gp_mu"][:, 0], "GP_mean_j2_Nm": rs["gp_mu"][:, 1],
    "GP_sd_j1_Nm": rs["gp_sd"][:, 0], "GP_sd_j2_Nm": rs["gp_sd"][:, 1]})
ra = rs["resid_acc"]
ls = [[float(x) for x in re.search(r"length_scale=\[([^\]]+)\]", k).group(1).split(",")] for k in ra["gp_kernels"]]
S["GP_ARD_lengthscales"] = pd.DataFrame({"input": ["q1", "q2", "qdot1", "qdot2", "qddot1", "qddot2"],
    "lengthscale_GP_joint1": ls[0], "lengthscale_GP_joint2": ls[1],
    "relevance_GP_joint1": 1 / np.array(ls[0]), "relevance_GP_joint2": 1 / np.array(ls[1])})

# ---------------- tracking Monte Carlo ----------------
MC = mc["MC"]; ctr = list(MC.keys()); rows = []
for c in ctr:
    for i in range(len(mc["mp"])):
        rows.append(dict(trial_id=i + 1, controller=c, payload_kg=mc["mp"][i], friction_scale=mc["fs"][i], speed_scale=mc["sp"][i],
                         rmse_mrad=MC[c]["rmse"][i] * 1e3, peak_error_mrad=MC[c]["emax"][i] * 1e3,
                         mechanical_energy_J=MC[c]["energy"][i], rms_torque_Nm=MC[c]["tau_rms"][i]))
S["Tracking_MC_trials"] = pd.DataFrame(rows)
k = int(np.argsort(mc["mp"])[len(mc["mp"]) // 2]); t = MC["CTC"]["t"]
ts = {"time_s": t, "q1_ref_rad": MC["CTC"]["qr"][:, k, 0], "q2_ref_rad": MC["CTC"]["qr"][:, k, 1]}
for c in ctr:
    tag = c.replace(" + ", "_").replace(" ", "_")
    ts[f"{tag}_q1_rad"] = MC[c]["q"][:, k, 0]; ts[f"{tag}_q2_rad"] = MC[c]["q"][:, k, 1]
    ts[f"{tag}_error_norm_mrad"] = np.linalg.norm(MC[c]["e"][:, k, :], axis=1) * 1e3
    ts[f"{tag}_tau1_Nm"] = MC[c]["tau"][:, k, 0]; ts[f"{tag}_tau2_Nm"] = MC[c]["tau"][:, k, 1]
S["Tracking_timeseries_trial"] = pd.DataFrame(ts)
S["Controller_step_time"] = pd.DataFrame({"controller": list(mc["ct_ms"]), "median_step_time_ms": list(mc["ct_ms"].values())})

# ---------------- payload-speed grid ----------------
G = grid["GRID"]; rows = []
for c in G:
    for i, p in enumerate(grid["pg"]):
        for j, s in enumerate(grid["sg"]):
            rows.append(dict(controller=c, payload_kg=p, speed_scale=s, rmse_mrad=G[c]["rmse"][i, j] * 1e3, mechanical_energy_J=G[c]["energy"][i, j]))
S["Robustness_grid"] = pd.DataFrame(rows)

# ---------------- planning ----------------
R = pl["R"]; ORC = pl["ORC"]; rows = []
for c, lst in R.items():
    for i, x in enumerate(lst):
        rows.append(dict(problem_id=i + 1, planner=c, success=bool(x["ok"]), path_length_rad=x["cost"], oracle_length_rad=ORC[i],
                         length_over_oracle=x["cost"] / ORC[i], time_to_first_path_ms=x["t_first"] * 1e3, total_time_ms=x["t_total"] * 1e3,
                         collision_checks=x["checks"], tree_or_roadmap_nodes=x["nodes"],
                         iterations_to_first_path=x.get("it_first", np.nan)))
S["Planning_problems"] = pd.DataFrame(rows)
H = {kk: np.array(v) / ORC[:, None] for kk, v in pl["HIST"].items()}; rows = []
for kk, v in H.items():
    for it in [1, 10, 25, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1250, 1500]:
        col = v[:, it - 1]; fin = np.isfinite(col)
        rows.append(dict(planner=kk, iteration=it, fraction_solved=fin.mean(),
                         median_length_over_oracle=np.median(col[fin]) if fin.any() else np.nan,
                         q1_length_over_oracle=np.percentile(col[fin], 25) if fin.any() else np.nan,
                         q3_length_over_oracle=np.percentile(col[fin], 75) if fin.any() else np.nan))
S["Planning_anytime_summary"] = pd.DataFrame(rows)
full = []
for kk, v in H.items():
    for i in range(v.shape[0]):
        full.append(pd.DataFrame({"planner": kk, "problem_id": i + 1, "iteration": np.arange(1, v.shape[1] + 1), "best_length_over_oracle": v[i]}))
planning_traces = pd.concat(full)   # 180 000 rows: CSV only

# ---------------- gain tuning ----------------
rows = []
for name, key in [("Random search", "Jr"), ("Genetic algorithm", "Jg"), ("Bayesian optimisation (GP-EI)", "Jb")]:
    Jm = bo["raw"][key]; best = np.minimum.accumulate(Jm, axis=1)
    for s_ in range(Jm.shape[0]):
        for e in range(Jm.shape[1]):
            rows.append(dict(optimizer=name, seed=s_ + 1, evaluation=e + 1, objective_J=Jm[s_, e], best_so_far_J=best[s_, e]))
S["Gain_tuning_traces"] = pd.DataFrame(rows)
S["Gain_tuning_best"] = pd.DataFrame({"parameter": ["Kp1", "Kp2", "Ki1", "Ki2", "Kd1", "Kd2"], "best_BO_gain": bo["gbest"],
                                      "lower_bound": [50, 50, 1, 1, 2, 2], "upper_bound": [2000, 2000, 1000, 1000, 200, 200]})

# ---------------- statistics and result tables ----------------
t8 = st["t8"].copy(); S["Statistics_pairwise"] = t8
S["Statistics_omnibus"] = pd.DataFrame([dict(test="Friedman (tracking RMSE, 4 controllers, n=30)", statistic=st["fr"][0], p_value=st["fr"][1])])
for f in sorted((ROOT / "tables").glob("Table_*.csv")):        # manuscript Tables 1-16
    S[f.stem[:31]] = pd.read_csv(f)

# ---------------- references ----------------
rows = []
for d, r in sorted(B.items(), key=lambda kv: kv[1]["cite"].lower()):
    v = ver.get(d, {})
    rows.append(dict(in_text_citation=r["cite"], authors="; ".join(f"{a[0]}, {a[1]}" for a in r["authors"]), year=r["year"], title=r["title"],
                     journal=r["journal"], volume=r["volume"], issue=r.get("issue"), pages_or_article=r["page"], doi=d,
                     doi_url=f"https://doi.org/{d}", crossref_reverification=v.get("status", "")))
S["References"] = pd.DataFrame(rows)

# ---------------- README / data dictionary sheet ----------------
info = [("Workbook", "Complete data pack for 'Machine Learning-Driven Optimization for Industrial Robot Control and Autonomous Motion Planning Using Python'"),
        ("Authors", "Giriraj Mannayee (corresponding, m.giriraj@vit.ac.in) and Moulika Grandhi, Vellore Institute of Technology (VIT), Vellore 632014, India"),
        ("Nature of data", "All values are simulation outputs generated by the scripts in this repository; no physical-robot measurements."),
        ("Units", "mm, mrad, rad, N·m, J, ms, kg as stated in each column name"),
        ("Planning traces", "Per-iteration anytime traces (180 000 rows) are in data/csv/Planning_anytime_traces.csv only")]
info += [(k, f"{len(v)} rows × {v.shape[1]} columns") for k, v in S.items()]
S = {"README": pd.DataFrame(info, columns=["item", "description"]), **S}

out = ROOT / "data"; (out / "csv").mkdir(parents=True, exist_ok=True)
with pd.ExcelWriter(out / "ML_Robot_Datasheet.xlsx", engine="openpyxl") as xw:
    for k, v in S.items():
        v.to_excel(xw, sheet_name=k[:31], index=False)
        v.to_csv(out / "csv" / f"{k}.csv", index=False)
planning_traces.to_csv(out / "csv" / "Planning_anytime_traces.csv", index=False)

# readable workbook: bold frozen header, fitted column widths, hyperlinked contents on the README sheet
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.hyperlink import Hyperlink
wb = load_workbook(out / "ML_Robot_Datasheet.xlsx")
head = PatternFill("solid", fgColor="DDE6F0")
for ws in wb.worksheets:
    ws.freeze_panes = "A2"
    for c in ws[1]:
        c.font = Font(bold=True); c.fill = head; c.alignment = Alignment(wrap_text=True, vertical="top")
    for col in ws.columns:
        w = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
        ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 60)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            if isinstance(c.value, float): c.number_format = "0.0000"
rd = wb["README"]
for r in range(2, rd.max_row + 1):
    name = rd.cell(r, 1).value
    if name in wb.sheetnames or (name and name[:31] in wb.sheetnames):
        rd.cell(r, 1).hyperlink = Hyperlink(ref=rd.cell(r, 1).coordinate, location=f"'{name[:31]}'!A1"); rd.cell(r, 1).font = Font(color="1F4E99", underline="single")
wb.save(out / "ML_Robot_Datasheet.xlsx")
print("sheets:", len(S), "->", out / "ML_Robot_Datasheet.xlsx")

# ---------------- references: BibTeX + CSV + verification report ----------------
ref = ROOT / "references"; ref.mkdir(exist_ok=True)
S["References"].to_csv(ref / "references.csv", index=False)
def key(r, used):
    fam = re.sub(r"[^A-Za-z]", "", (r["authors"][0][0] if r["authors"] else "anon")) or "anon"
    k = f"{fam}{r['year']}"; base = k; i = 0
    while k in used: i += 1; k = base + "abcdefghijklmnopqrstuvwxyz"[i - 1]
    used.add(k); return k
used, out = set(), []
for d, r in sorted(B.items(), key=lambda kv: kv[1]["cite"].lower()):
    au = " and ".join(f"{a[0]}, {a[1]}".strip(", ") for a in r["authors"])
    f = {"author": au, "title": r["title"], "journal": r["journal"], "year": r["year"], "volume": r["volume"],
         "number": r.get("issue"), "pages": str(r["page"]).replace("-", "--"), "doi": d}
    out.append(f"@article{{{key(r, used)},\n" + ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items() if v not in (None, "")) + "\n}\n")
(ref / "references.bib").write_text("\n".join(out), encoding="utf-8")
okn = (S["References"]["crossref_reverification"] == "OK").sum()
(ref / "VERIFICATION.md").write_text(
    f"# Reference verification\n\nAll {len(B)} references are peer-reviewed journal articles (no conference papers, books or patents).\n"
    f"Each DOI was resolved against the Crossref REST API and the authors, title, journal, volume, issue and pages were compared with the manuscript entry.\n\n"
    f"- Entries checked: {len(B)}\n- Re-verification status OK: {okn}\n\n"
    "Per-entry status is in the `crossref_reverification` column of `references.csv` and in the *References* sheet of `data/ML_Robot_Datasheet.xlsx`.\n",
    encoding="utf-8")
print("references:", len(B), "OK:", okn)
