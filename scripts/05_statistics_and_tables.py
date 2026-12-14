"""Statistics (Friedman, Wilcoxon-Holm, Cliff's delta, Kruskal-Wallis, Mann-Whitney) and result tables (manuscript Tables 5-16).
Reads the raw results and writes CSV tables to build/tables. Output also: stats.pkl."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from robotml.config import CACHE, BUILD
os.chdir(BUILD); os.makedirs("tables", exist_ok=True)
import numpy as np, pickle, os, pandas as pd
from scipy import stats

mc=pickle.load(open(CACHE+"mc.pkl","rb")); MC=mc["MC"]; grid=pickle.load(open(CACHE+"grid.pkl","rb")); pl=pickle.load(open(CACHE+"plan.pkl","rb"))
ik=pickle.load(open(CACHE+"ik_res.pkl","rb")); rs=pickle.load(open(CACHE+"resid.pkl","rb")); bo=pickle.load(open(CACHE+"bo.pkl","rb"))
def cliffs(a,b):
    a=np.asarray(a); b=np.asarray(b); return ((a[:,None]>b[None]).sum()-(a[:,None]<b[None]).sum())/(len(a)*len(b))
def boot_ci(a,b,f=cliffs,B=2000,seed=0):
    r=np.random.default_rng(seed); n=len(a); v=[]
    for _ in range(B):
        i=r.integers(n,size=n); v.append(f(a[i],b[i]))   # paired resampling
    return np.percentile(v,[2.5,97.5])
def holm(p):
    p=np.asarray(p); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for k,i in enumerate(o): run=max(run,(m-k)*p[i]); adj[i]=min(1,run)
    return adj
ctr=list(MC.keys())
# ---- Table 7: tracking Monte Carlo ----
def mi(x,s=1): x=np.asarray(x)*s; return f"{np.median(x):.2f} [{np.percentile(x,25):.2f}–{np.percentile(x,75):.2f}]"
t7=pd.DataFrame([dict(Controller=c, RMSE_mrad=mi(MC[c]["rmse"],1e3), Max_error_mrad=mi(MC[c]["emax"],1e3),
     Mechanical_energy_J=mi(MC[c]["energy"]), RMS_torque_Nm=mi(MC[c]["tau_rms"]),
     RMSE_reduction_vs_CTC_pct=f"{100*(1-np.median(MC[c]['rmse']/MC['CTC']['rmse'])):.1f}") for c in ctr])
print(t7.to_string()); t7.to_csv("tables/Table07_tracking_montecarlo.csv",index=False)
# ---- Table 8: statistics ----
fr=stats.friedmanchisquare(*[MC[c]["rmse"] for c in ctr]); print("Friedman chi2=%.2f p=%.2e"%(fr.statistic,fr.pvalue))
pairs=[("CTC + MLP residual","CTC"),("CTC + GP residual","CTC"),("CTC + MLP residual","PID"),("CTC + GP residual","PID"),("CTC","PID"),("CTC + MLP residual","CTC + GP residual")]
rows=[]; ps=[]
for a,b in pairs:
    w=stats.wilcoxon(MC[a]["rmse"],MC[b]["rmse"]); ps.append(w.pvalue)
    d=cliffs(MC[a]["rmse"],MC[b]["rmse"]); lo,hi=boot_ci(MC[a]["rmse"],MC[b]["rmse"])
    rows.append(dict(Comparison=f"{a} vs {b}", Median_paired_diff_mrad=f"{1e3*np.median(MC[a]['rmse']-MC[b]['rmse']):.2f}", Wilcoxon_W=f"{w.statistic:.0f}",
                     p_raw=w.pvalue, Cliffs_delta=f"{d:.3f}", CI=f"[{lo:.3f}, {hi:.3f}]", d=d, lo=lo, hi=hi))
ph=holm(ps)
for r,p in zip(rows,ph): r["p_Holm"]=p
t8=pd.DataFrame(rows); print(t8.to_string())
t8.assign(p_raw=t8.p_raw.map(lambda v:f"{v:.2e}"),p_Holm=t8.p_Holm.map(lambda v:f"{v:.2e}"))[["Comparison","Median_paired_diff_mrad","Wilcoxon_W","p_Holm","Cliffs_delta","CI"]].to_csv("tables/Table08_statistics.csv",index=False)
# ---- Table 9: robustness grid ----
G=grid["GRID"]; pg=grid["pg"]; sg=grid["sg"]
t9=pd.DataFrame([dict(Controller=c, Mean_RMSE_mrad=f"{1e3*G[c]['rmse'].mean():.2f}", Worst_RMSE_mrad=f"{1e3*G[c]['rmse'].max():.2f}",
     Worst_case_condition=f"{pg[np.unravel_index(G[c]['rmse'].argmax(),G[c]['rmse'].shape)[0]]:.1f} kg, {sg[np.unravel_index(G[c]['rmse'].argmax(),G[c]['rmse'].shape)[1]]:.2f}x",
     RMSE_at_trained_payload_mrad=f"{1e3*G[c]['rmse'][3,2]:.2f}", Spread_max_over_min=f"{G[c]['rmse'].max()/G[c]['rmse'].min():.1f}") for c in G])
print(t9.to_string()); t9.to_csv("tables/Table09_robustness_grid.csv",index=False)
# ---- planning stats ----
R=pl["R"]; ORC=pl["ORC"]; NM=list(R.keys())
rows=[]
for k in NM:
    ok=np.array([x["ok"] for x in R[k]]); c=np.array([x["cost"] for x in R[k]])/ORC; tf=np.array([x["t_first"] for x in R[k]])*1e3
    ch=np.array([x["checks"] for x in R[k]]); tt=np.array([x["t_total"] for x in R[k]])*1e3
    rows.append(dict(Planner=k, Success_pct=f"{100*ok.mean():.1f}", Cost_over_oracle=f"{np.nanmedian(c):.3f} [{np.nanpercentile(c,25):.3f}–{np.nanpercentile(c,75):.3f}]",
        Time_to_first_ms=f"{np.nanmedian(tf):.1f} [{np.nanpercentile(tf,25):.1f}–{np.nanpercentile(tf,75):.1f}]", Total_time_ms=f"{np.median(tt):.0f}", Collision_checks=f"{np.median(ch):.0f}"))
t10=pd.DataFrame(rows); print(t10.to_string()); t10.to_csv("tables/Table10_planning.csv",index=False)
a=np.array([x["t_first"] for x in R["LS-RRT* (learned sampler)"]]); b=np.array([x["t_first"] for x in R["RRT*"]]); m=np.isfinite(a)&np.isfinite(b)
w=stats.wilcoxon(a[m],b[m]); print("t_first LS vs RRT*: n=%d W=%.0f p=%.3e median ratio %.3f cliff %.3f"%(m.sum(),w.statistic,w.pvalue,np.median(a[m]/b[m]),cliffs(a[m],b[m])))
ia=np.array([x["it_first"] for x in R["LS-RRT* (learned sampler)"]]); ib=np.array([x["it_first"] for x in R["RRT*"]]); m2=np.isfinite(ia)&np.isfinite(ib)
w2=stats.wilcoxon(ia[m2],ib[m2]); print("it_first LS vs RRT*: medians %.0f vs %.0f p=%.3e"%(np.median(ia[m2]),np.median(ib[m2]),w2.pvalue))
ca=np.array([x["cost"] for x in R["LS-RRT* (learned sampler)"]])/ORC; cb=np.array([x["cost"] for x in R["RRT*"]])/ORC; m3=np.isfinite(ca)&np.isfinite(cb)
w3=stats.wilcoxon(ca[m3],cb[m3]); print("cost LS vs RRT*: p=%.3e cliff %.3f"%(w3.pvalue,cliffs(ca[m3],cb[m3])))
cr=np.array([x["cost"] for x in R["RRT"]])/ORC; m4=np.isfinite(cr)&np.isfinite(cb); w4=stats.wilcoxon(cb[m4],cr[m4]); print("cost RRT* vs RRT p=%.3e cliff %.3f"%(w4.pvalue,cliffs(cb[m4],cr[m4])))
# convergence summaries from traces
H={k:np.array(v)/ORC[:,None] for k,v in pl["HIST"].items()}
for k,v in H.items():
    for it in [100,250,500,1000,1499]: print(k,it,"success %.1f%%"%(100*np.isfinite(v[:,it]).mean()),"median cost %.3f"%np.nanmedian(v[:,it]))
pickle.dump(dict(t8=t8,pl_stats=dict(tf=(w.pvalue,np.median(a[m]/b[m]),cliffs(a[m],b[m]),m.sum()),it=(np.median(ia[m2]),np.median(ib[m2]),w2.pvalue),
     cost=(w3.pvalue,cliffs(ca[m3],cb[m3])),cost_rrt=(w4.pvalue,cliffs(cb[m4],cr[m4]))),fr=(fr.statistic,fr.pvalue)),open(CACHE+"stats.pkl","wb"))

# ---------------- tables 5-10, 15, 16 ----------------
import numpy as np, pickle, os, pandas as pd
from scipy import stats

mc=pickle.load(open(CACHE+"mc.pkl","rb")); ik=pickle.load(open(CACHE+"ik_res.pkl","rb")); rs=pickle.load(open(CACHE+"resid.pkl","rb")); bo=pickle.load(open(CACHE+"bo.pkl","rb")); pl=pickle.load(open(CACHE+"plan.pkl","rb"))
# Table 1 – simulation/software settings
t1=pd.DataFrame([
 ["Software","Python 3.13; NumPy 2.5.3; SciPy 1.18.1; scikit-learn 1.9.1; Matplotlib 3.11.2","All experiments","Open-source stack","Single-thread timing","Two-core cloud CPU, no GPU"],
 ["Integrator","Fixed-step RK4, zero-order-hold torque","Control experiments","Δt = 1 ms (1 kHz)","Simulated time 10 s per trial","First 1 s excluded from metrics"],
 ["Sensor noise","Gaussian on q and q̇","Control experiments","σq = 1×10⁻⁴ rad","σq̇ = 1×10⁻³ rad/s","Acceleration noise 0.05 rad/s² in training data"],
 ["Actuator limits","Torque saturation","Control experiments","|τ1| ≤ 120 N·m","|τ2| ≤ 60 N·m","Applied to every controller"],
 ["Monte Carlo design","Paired random conditions","Tracking (Section 5.3)","30 trials","Payload U(1, 2) kg; friction ×U(0.8, 1.2)","Speed ×U(0.8, 1.2); random phase"],
 ["Planning benchmark","Oracle-verified problems","Planning (Section 5.5)","60 feasible problems","Oracle: PRM, 2000 nodes, k = 15","67 infeasible draws discarded"]],
 columns=["Item","Setting","Scope","Value 1","Value 2","Remarks"])
t1.to_csv("tables/Table01_simulation_settings.csv",index=False)
# Table 2 – UR5 DH
t2=pd.DataFrame([[i+1,th,d,a,al,lim] for i,(th,d,a,al,lim) in enumerate([
 ("q1","0.089159","0","π/2","[−π, π]"),("q2","0","−0.425","0","[−0.9π, −0.2]"),("q3","0","−0.39225","0","[0.2, 0.85π]"),
 ("q4","0.10915","0","π/2","[−π, π]"),("q5","0.09465","0","−π/2","[0.2, π−0.2]"),("q6","0.0823","0","0","[−π, π]")])],
 columns=["Joint i","θi (rad)","di (m)","ai (m)","αi (rad)","Sampled range (rad)"])
t2.to_csv("tables/Table02_UR5_DH.csv",index=False)
# Table 3 – 2-link arm
t3=pd.DataFrame([
 ["Link 1","Length l1","0.45 m","Mass m1","4.5 kg","Nominal model: −10 % mass and inertia"],
 ["Link 2","Length l2","0.35 m","Mass m2","2.8 kg","Nominal model: +10 % mass and inertia"],
 ["Centres of mass","lc1 = l1/2","0.225 m","lc2 = l2/2","0.175 m","Uniform slender links, I = m l²/12"],
 ["Payload","Training value","1.5 kg","Test range","0–3 kg","Point mass at tip; absent from nominal model"],
 ["Viscous friction","Fv1","1.2 N·m·s/rad","Fv2","0.8 N·m·s/rad","Absent from nominal model"],
 ["Coulomb friction","Fc1","1.5 N·m","Fc2","1.0 N·m","tanh(q̇/0.01) smoothing"]],
 columns=["Element","Parameter","Value","Parameter ","Value ","Remarks"])
t3.to_csv("tables/Table03_arm_parameters.csv",index=False)
# Table 4 – ML hyper-parameters
ra=rs["resid_acc"]
t4=pd.DataFrame([
 ["MLP inverse kinematics","9 → 12 (sin/cos of q)","256-256-128, ReLU","Adam, lr 10⁻³, batch 256, early stopping","60 000 poses","Ensures continuous targets for revolute joints"],
 ["MLP residual dynamics","6 → 2 (Δτ)","128-128, tanh","Adam, lr 10⁻³, batch 256, early stopping",f"{ra['n_mlp']} samples","Inference coded as dense NumPy forward pass"],
 ["GP residual dynamics","6 → 1 per joint","ARD-RBF + white noise","Marginal-likelihood fit, 1 restart",f"{ra['n_gp']} samples","Exact GP; batched mean used online"],
 ["Learned sampler","Start, goal, obstacles → q","k-NN (k = 5) + Gaussian kernel","Bandwidth 0.12 rad, 50 % mixing","150 oracle paths","Uniform sampling retained for completeness"],
 ["Bayesian optimiser","6 log-gains → J","GP Matérn-5/2 + noise","Expected improvement, 3000 candidates","8 LHS + 32 EI","Search box: Kp 50–2000, Ki 1–1000, Kd 2–200"],
 ["Genetic algorithm","6 log-gains → J","Population 8, 5 generations","Tournament, blend crossover, 30 % mutation","40 evaluations","Elitism of two individuals"]],
 columns=["Model","Input → output","Architecture / kernel","Training / acquisition","Data budget","Remarks"])
t4.to_csv("tables/Table04_ml_hyperparameters.csv",index=False)
# Table 5 – IK
res=ik["res"]; rows=[]
for k,r in res.items():
    pos=np.array(r["pos"])*1e3; ok=np.array(r["ok"]); it=np.array(r["it"]); ms=np.array(r["ms"])
    rows.append([k,f"{100*ok.mean():.1f}",f"{np.median(pos):.4f}",f"{np.percentile(pos,95):.3f}",f"{it.mean():.1f}",f"{np.median(ms):.2f} / {np.percentile(ms,95):.2f}"])
t5=pd.DataFrame(rows,columns=["Method","Success rate (%)","Median position error (mm)","95th-pct position error (mm)","Mean DLS iterations","Solve time median / P95 (ms)"])
print(t5.to_string()); t5.to_csv("tables/Table05_ik_results.csv",index=False)
# Table 6 – residual models
t6=pd.DataFrame([[m, f"{ra[k+'_rmse'][0]:.3f}", f"{ra[k+'_rmse'][1]:.3f}", f"{ra[k+'_r2'][0]:.4f} / {ra[k+'_r2'][1]:.4f}",
   f"{ra[k+'_train_s']:.0f}", cov] for m,k,cov in [("MLP residual","mlp","n/a (point estimate)"),("GP residual","gp",f"{100*ra['cover95'][0]:.1f} / {100*ra['cover95'][1]:.1f}")]],
   columns=["Model","RMSE joint 1 (N·m)","RMSE joint 2 (N·m)","R² joint 1 / 2","Training time (s)","95 % interval coverage, joint 1 / 2 (%)"])
print(t6.to_string(), "residual SD", ra["resid_sd"]); t6.to_csv("tables/Table06_residual_models.csv",index=False)
# Table 11 – BO
bt=bo["best_traces"]; rows=[]; fb=bt["Bayesian optimisation (GP-EI)"][:,-1]
for k,v in bt.items():
    f=v[:,-1]; hit=[(np.argmax(r<=0.6)+1) if (r<=0.6).any() else np.nan for r in v]
    p="—" if k.startswith("Bayes") else f"{stats.mannwhitneyu(fb,f).pvalue:.1e}"
    rows.append([k,f"{np.median(f):.3f} [{np.percentile(f,25):.3f}–{np.percentile(f,75):.3f}]",f"{f.min():.3f}",
                 f"{np.isfinite(hit).sum()}/10",(f"{np.nanmedian(hit):.0f}" if np.isfinite(hit).any() else "not reached"),p])
t11=pd.DataFrame(rows,columns=["Optimiser","Final best J, median [IQR]","Best J over seeds","Seeds reaching J ≤ 0.6","Median evaluations to J ≤ 0.6","Mann–Whitney p vs BO"])
print(t11.to_string()); t11.to_csv("tables/Table11_gain_optimisation.csv",index=False)
# Table 12 – computation
ct=mc["ct_ms"]; ikms={k:np.array(r["ms"]) for k,r in res.items()}; R=pl["R"]
def tf(k): return np.nanmedian([x["t_first"] for x in R[k]])*1e3
t12=pd.DataFrame([
 ["PID","Control step",f"{ct['PID']:.4f}","1 ms (1 kHz)",f"{100*ct['PID']/1:.1f}","—"],
 ["CTC","Control step",f"{ct['CTC']:.4f}","1 ms (1 kHz)",f"{100*ct['CTC']/1:.1f}","—"],
 ["CTC + MLP residual","Control step",f"{ct['CTC + MLP residual']:.4f}","1 ms (1 kHz)",f"{100*ct['CTC + MLP residual']:.1f}",f"{ra['mlp_train_s']:.0f}"],
 ["CTC + GP residual","Control step",f"{ct['CTC + GP residual']:.4f}","1 ms (1 kHz)",f"{100*ct['CTC + GP residual']:.1f}",f"{ra['gp_train_s']:.0f}"],
 ["Hybrid IK (MLP + DLS)","One pose",f"{np.median(ikms['MLP + DLS (hybrid)']):.2f}","8 ms (125 Hz)",f"{100*np.median(ikms['MLP + DLS (hybrid)'])/8:.1f}",f"{ik['ik_lc'][-1]['train_s']:.0f}"],
 ["LS-RRT*","First feasible path",f"{tf('LS-RRT* (learned sampler)'):.1f}","100 ms (re-plan)",f"{tf('LS-RRT* (learned sampler)'):.1f}","Oracle library built offline"]],
 columns=["Module","Operation","Median latency (ms)","Real-time budget","Budget used (%)","Offline training (s)"])
print(t12.to_string()); t12.to_csv("tables/Table12_computation.csv",index=False)

# ---------------- supporting numbers quoted in the text ----------------
import numpy as np, pickle, os

d=pickle.load(open(CACHE+"ik_res.pkl","rb"))
print("IK final val R2 %.3f, max %.3f, epochs %d"%(d["val"][-1],max(d["val"]),len(d["loss"])))
for k,r in d["res"].items(): print(k,"median iters",np.median(r["it"]),"max",np.max(r["it"]), "ori median deg %.4f"%np.degrees(np.median(r["ori"])))
h=d["res"]["MLP + DLS (hybrid)"]; dh=d["res"]["DLS (home seed)"]
print("hybrid fails",500-sum(h["ok"]),"home fails",500-sum(dh["ok"]))
mc=pickle.load(open(CACHE+"mc.pkl","rb")); MC=mc["MC"]
print("payload range %.2f-%.2f"%(mc["mp"].min(),mc["mp"].max()))
print("MLP better than GP in", int((MC["CTC + MLP residual"]["rmse"]<MC["CTC + GP residual"]["rmse"]).sum()),"of 30 trials")
print("PID better than CTC in", int((MC["PID"]["rmse"]<MC["CTC"]["rmse"]).sum()))
g=pickle.load(open(CACHE+"grid.pkl","rb"))["GRID"]; r=g["CTC + MLP residual"]["rmse"]/g["CTC"]["rmse"]; rg=g["CTC + GP residual"]["rmse"]/g["CTC"]["rmse"]
print("MLP/CTC ratio range %.2f-%.2f, row0 %.2f-%.2f, row 3kg %.2f-%.2f"%(r.min(),r.max(),r[0].min(),r[0].max(),r[-1].min(),r[-1].max()))
print("GP/CTC ratio range %.2f-%.2f, 0 kg %.2f-%.2f"%(rg.min(),rg.max(),rg[0].min(),rg[0].max()))
print("GP worse than PID cells:", int((g["CTC + GP residual"]["rmse"]>g["PID"]["rmse"]).sum()), "MLP worse than PID cells:", int((g["CTC + MLP residual"]["rmse"]>g["PID"]["rmse"]).sum()))
pl=pickle.load(open(CACHE+"plan.pkl","rb")); R=pl["R"]
fails={k:[i for i,x in enumerate(v) if not x["ok"]] for k,v in R.items()}; print("failures",fails)
print("oracle cost median %.3f rad"%np.median(pl["ORC"]))
