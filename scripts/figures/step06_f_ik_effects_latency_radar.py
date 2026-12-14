"""Figure generation step 06 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
import pandas as pd
d = pickle.load(open(CACHE+"ik_res.pkl","rb")); res=d["res"]; mc=pickle.load(open(CACHE+"mc.pkl","rb")); MC=mc["MC"]
pl=pickle.load(open(CACHE+"plan.pkl","rb")); g=pickle.load(open(CACHE+"grid.pkl","rb")); G=g["GRID"]; st=pickle.load(open(CACHE+"stats.pkl","rb")); t8=st["t8"]
# Methods: Fig03_ik_comparison.jpg
# 1. 500 held-out UR5 poses solved by four IK methods; DLS: damping 0.05, tolerance 0.1 mm / 1e-3 rad, 150 iterations max.
# 2. (a) empirical CDF of final position error (log x, values below 1e-3 mm drawn at 1e-3); dotted line = 0.1 mm success tolerance.
# 3. (b) DLS iterations per pose as box plots (whiskers 1.5 IQR, outliers hidden); MLP-only omitted (no iterations).
# 4. (c) empirical CDF of wall-clock solve time per pose (single thread, Python); MLP inference time included in the hybrid.
fig, axs = plt.subplots(1,3,figsize=(7.2,2.95))
meths=list(res.keys()); short={"DLS (home seed)":"DLS-home","DLS (5 random restarts)":"DLS-restart","MLP only":"MLP only","MLP + DLS (hybrid)":"Hybrid (MLP + DLS)"}
ls={"DLS (home seed)":"-","DLS (5 random restarts)":"--","MLP only":"-.","MLP + DLS (hybrid)":"-"}
ax=axs[0]
for m in meths:
    x=np.sort(np.maximum(np.array(res[m]["pos"])*1e3,1e-3)); ax.step(x,np.arange(1,len(x)+1)/len(x),color=COL[m],ls=ls[m],where="post",label=short[m])
ax.axvline(0.1,color="k",ls=":",lw=0.8); ax.set_xscale("log"); ax.set_xlabel("Position error (mm)"); ax.set_ylabel("Cumulative fraction of poses")
ax.set_xlim(5e-4,3e3); ax.set_ylim(-0.02,1.04); ax.set_title("Error distribution"); panel_letter(ax,"a")
ax=axs[1]; mm=[m for m in meths if m!="MLP only"]
bp=ax.boxplot([res[m]["it"] for m in mm],widths=0.55,showfliers=False,patch_artist=True,medianprops=dict(color="k"))
for p,m in zip(bp["boxes"],mm): p.set_facecolor(COL[m]); p.set_alpha(0.75)
ax.set_xticks([1,2,3],["DLS-home","DLS-restart","Hybrid"]); ax.set_ylabel("DLS iterations per pose"); ax.set_title("Iterations to converge")
ax.tick_params(axis="x",which="minor",bottom=False,top=False); panel_letter(ax,"b")
ax=axs[2]
for m in meths:
    x=np.sort(res[m]["ms"]); ax.step(x,np.arange(1,len(x)+1)/len(x),color=COL[m],ls=ls[m],where="post")
ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.set_xlabel("Solve time (ms)"); ax.set_ylabel("Cumulative fraction of poses"); ax.set_ylim(-0.02,1.04); ax.set_title("Computation time")
panel_letter(ax,"c")
fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",ncol=4,bbox_to_anchor=(0.5,1.0),fontsize=7)
fig.tight_layout(rect=(0,0,1,0.91)); save_fig(fig,"Fig03_ik_comparison",7.2)

# Methods: Fig09_effect_sizes.jpg
# 1. Paired comparisons of joint RMSE over the 30 Monte Carlo trials. Point = Cliff's delta (share of trial pairs where the first controller has higher RMSE minus the reverse share).
# 2. Bars = 95 % bootstrap interval (2000 paired resamples). p = two-sided Wilcoxon signed-rank, Holm-adjusted over the six comparisons.
# 3. Negative delta = first-named controller more accurate; dotted lines at |delta| = 0.474 mark the conventional "large" threshold.
fig, ax = plt.subplots(figsize=(7.2,2.6)); yy=np.arange(len(t8))[::-1]
lab={"CTC + MLP residual":"CTC+MLP","CTC + GP residual":"CTC+GP","CTC":"CTC","PID":"PID"}
for y,(_,r) in zip(yy,t8.iterrows()):
    a,b_=r["Comparison"].split(" vs "); col=COL[a]
    ax.plot([r["lo"],r["hi"]],[y,y],color=col,lw=2.2,solid_capstyle="butt"); ax.plot(r["d"],y,marker=MK[a],color=col,ms=7,mec="k",mew=0.6)
    ax.text(1.18,y,f"δ = {r['d']:.2f},  p(Holm) = {r['p_Holm']:.1e}",va="center",fontsize=7,transform=ax.get_yaxis_transform() if False else ax.transData)
ax.set_yticks(yy,[f"{lab[c.split(' vs ')[0]]} vs {lab[c.split(' vs ')[1]]}" for c in t8["Comparison"]]); ax.tick_params(axis="y",which="minor",left=False,right=False)
ax.axvline(0,color="k",lw=0.8); [ax.axvline(v,color="0.5",ls=":",lw=0.8) for v in (-0.474,0.474)]
ax.set_xlim(-1.1,1.1); ax.set_ylim(-0.6,len(t8)-0.4); ax.set_xlabel("Cliff's δ for RMSE (negative = first controller better)")
ax.set_title("Five of six differences are large; MLP vs GP is small but consistent"); fig.subplots_adjust(left=0.19,right=0.72,bottom=0.2,top=0.88)
save_fig(fig,"Fig09_effect_sizes",7.2)

# Methods: Fig14_latency_budget.jpg
# 1. Median wall-clock latency of each module (single CPU thread, Python/NumPy), log x; points show the per-query spread where repeated queries exist.
# 2. Control steps: 3000 calls on one robot state; IK: 500 test poses; planning: time to the first path on 60 problems.
# 3. Vertical black ticks mark the real-time budget assumed for each module (1 ms control loop, 8 ms IK at 125 Hz, 100 ms re-planning).
t12=pd.read_csv("tables/Table12_computation.csv")
fig, ax = plt.subplots(figsize=(7.2,2.8))
mods=["PID","CTC","CTC + MLP residual","CTC + GP residual","Hybrid IK (MLP + DLS)","LS-RRT*"]; budget=[1,1,1,1,8,100]
spreads={"Hybrid IK (MLP + DLS)":np.array(res["MLP + DLS (hybrid)"]["ms"]),"LS-RRT*":np.array([x["t_first"] for x in pl["R"]["LS-RRT* (learned sampler)"]])*1e3}
colm={"PID":COL["PID"],"CTC":COL["CTC"],"CTC + MLP residual":COL["CTC + MLP residual"],"CTC + GP residual":COL["CTC + GP residual"],"Hybrid IK (MLP + DLS)":COL["MLP + DLS (hybrid)"],"LS-RRT*":COL["LS-RRT* (learned sampler)"]}
rng=np.random.default_rng(4)
for i,(m,bu) in enumerate(zip(mods,budget)):
    y=len(mods)-1-i; v=float(t12.loc[t12.Module==m,"Median latency (ms)"].iloc[0])
    ax.barh(y,v-1e-3,height=0.55,color=colm[m],alpha=0.45,edgecolor=colm[m],left=1e-3)
    if m in spreads: s=spreads[m]; s=s[np.isfinite(s)]; ax.scatter(s,y+rng.uniform(-0.18,0.18,len(s)),s=4,color=colm[m],alpha=0.6,lw=0)
    ax.plot([bu,bu],[y-0.38,y+0.38],color="k",lw=1.6); ax.text(1.25e-3,y,f"median {v:g} ms",fontsize=6.5,va="center")
ax.set_xscale("log"); ax.set_xlim(1e-3,400); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}"))
ax.set_yticks(range(len(mods))[::-1],mods); ax.tick_params(axis="y",which="minor",left=False,right=False)
ax.set_xlabel("Latency (ms), log scale"); ax.set_title("Median latency of every module stays inside its real-time budget (black ticks)")
fig.tight_layout(); save_fig(fig,"Fig14_latency_budget",7.2)

# Methods: Fig15_radar_summary.jpg
# 1. Five criteria per controller, each scored as best value / this controller's value (1 = best of the four), from the 30-trial Monte Carlo medians,
# 2. the 35-point sensitivity grid (worst-case RMSE), and per-step compute time (headroom = 1 - latency/1 ms, relative to the best headroom).
ctr=list(MC.keys()); ct=mc["ct_ms"]
crit=["Median\nRMSE","Median\npeak error","Worst-case\nRMSE (grid)","Mechanical\nenergy","Compute\nheadroom"]
raw={c:[np.median(MC[c]["rmse"]),np.median(MC[c]["emax"]),G[c]["rmse"].max(),np.median(MC[c]["energy"])] for c in ctr}
sc={c:[min(raw[x][i] for x in ctr)/raw[c][i] for i in range(4)]+[(1-ct[c])/max(1-ct[x] for x in ctr)] for c in ctr}
ang=np.linspace(0,2*np.pi,len(crit),endpoint=False); angc=np.r_[ang,ang[0]]
fig=plt.figure(figsize=(3.5,3.6)); ax=fig.add_subplot(projection="polar"); ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
lsr={"PID":":","CTC":"--","CTC + MLP residual":"-","CTC + GP residual":"-."}
for c in ctr:
    v=np.r_[sc[c],sc[c][0]]; ax.plot(angc,v,color=COL[c],ls=lsr[c],lw=1.4,marker=MK[c],ms=3.5,label=c); ax.fill(angc,v,color=COL[c],alpha=0.06)
ax.set_xticks(ang,crit,fontsize=7); ax.set_ylim(0,1.05); ax.set_rlabel_position(144); ax.set_yticks([0.25,0.5,0.75,1.0],["0.25","0.5","0.75","1"],fontsize=6.5)
ax.tick_params(axis="x",pad=9); ax.grid(lw=0.4,color="0.8"); ax.spines["polar"].set_linewidth(0.8)
ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.1),ncol=2,fontsize=6.5)
fig.subplots_adjust(left=0.14,right=0.86,top=0.88,bottom=0.22); save_fig(fig,"Fig15_radar_summary",3.5)