"""Figure generation step 05 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
import matplotlib.colors as mcolors
if os.path.exists("figures/Fig12_bo_convergence.jpg"): os.remove("figures/Fig12_bo_convergence.jpg")   # renumbered to Fig13
# ---------- Fig07 spacing fix ----------
g=pickle.load(open(CACHE+"grid.pkl","rb")); G=g["GRID"]; pg=g["pg"]; sg=g["sg"]
# Methods: Fig07_robustness_heatmap.jpg
# 1. Deterministic sweep: tip payload 0–3 kg (step 0.5) x trajectory speed scale 0.5–1.5 (step 0.25), nominal friction, 8 s per run, metrics after 1 s.
# 2. Cell values: joint RMSE in mrad for CTC (a) and CTC + MLP residual (b); log colour scale shared by (a) and (b).
# 3. (c) ratio of CTC + MLP to CTC RMSE (diverging map centred on 1 = no change). The residual model was trained only at 1.5 kg (outlined row).
fig = plt.figure(figsize=(7.2,3.1))
gs = fig.add_gridspec(1,6,width_ratios=[1,1,0.06,0.42,1,0.06],wspace=0.12,left=0.08,right=0.91,bottom=0.16,top=0.88)
axs=[fig.add_subplot(gs[0]),fig.add_subplot(gs[1]),fig.add_subplot(gs[4])]; cax1=fig.add_subplot(gs[2]); cax2=fig.add_subplot(gs[5])
norm=mcolors.LogNorm(vmin=1,vmax=200)
for ax,c in [(axs[0],"CTC"),(axs[1],"CTC + MLP residual")]:
    Z=G[c]["rmse"]*1e3; im=ax.imshow(Z,origin="lower",cmap="viridis",norm=norm,aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j,i,f"{Z[i,j]:.0f}" if Z[i,j]>=10 else f"{Z[i,j]:.1f}",ha="center",va="center",fontsize=6.5,color="white" if Z[i,j]<40 else "black")
    ax.set_title(c)
cb=fig.colorbar(im,cax=cax1); cb.set_label("RMSE (mrad)",labelpad=1); cb.set_ticks([1,10,100],labels=["1","10","100"]); cb.ax.minorticks_off()
ratio=G["CTC + MLP residual"]["rmse"]/G["CTC"]["rmse"]
im2=axs[2].imshow(ratio,origin="lower",cmap="RdBu_r",norm=mcolors.TwoSlopeNorm(vcenter=1.0,vmin=0.0,vmax=2.0),aspect="auto")
for i in range(ratio.shape[0]):
    for j in range(ratio.shape[1]): axs[2].text(j,i,f"{ratio[i,j]:.2f}",ha="center",va="center",fontsize=6.5,color="white" if ratio[i,j]<0.3 else "black")
axs[2].set_title("RMSE ratio (b)/(a)"); cb2=fig.colorbar(im2,cax=cax2); cb2.set_label("Ratio (1 = no change)",labelpad=1); cb2.set_ticks([0,0.5,1,1.5,2]); cb2.ax.minorticks_off()
for i,ax in enumerate(axs):
    ax.set_xticks(range(len(sg)),[f"{s:g}" for s in sg]); ax.set_yticks(range(len(pg)),[f"{p:g}" for p in pg])
    if i==1: ax.set_yticklabels([])
    ax.minorticks_off(); ax.tick_params(top=False,right=False,direction="out"); ax.set_xlabel("Speed scale")
    ax.add_patch(matplotlib.patches.Rectangle((-0.5,2.5),len(sg),1,fill=False,ec="k",lw=1.2))
axs[0].set_ylabel("Payload (kg)"); axs[2].set_ylabel("Payload (kg)")
for a,l,dx in zip(axs,"abc",[-0.3,-0.12,-0.3]): panel_letter(a,l,dx=dx)
save_fig(fig,"Fig07_robustness_heatmap",7.2)

# ---------- Fig03 legend fix ----------
d = pickle.load(open(CACHE+"ik_res.pkl","rb")); res=d["res"]
# Methods: Fig03_ik_comparison.jpg
# 1. 500 held-out UR5 poses solved by four IK methods; DLS: damping 0.05, tolerance 0.1 mm / 1e-3 rad, 150 iterations max.
# 2. (a) empirical CDF of final position error (log x, values below 1e-3 mm drawn at 1e-3); dotted line = 0.1 mm success tolerance.
# 3. (b) DLS iterations per pose as box plots (whiskers 1.5 IQR, outliers hidden); MLP-only omitted (no iterations).
# 4. (c) empirical CDF of wall-clock solve time per pose (single thread, Python); MLP inference time included in the hybrid.
fig, axs = plt.subplots(1,3,figsize=(7.2,2.7))
meths=list(res.keys()); short={"DLS (home seed)":"DLS-home","DLS (5 random restarts)":"DLS-restart","MLP only":"MLP only","MLP + DLS (hybrid)":"Hybrid"}
ls={"DLS (home seed)":"-","DLS (5 random restarts)":"--","MLP only":"-.","MLP + DLS (hybrid)":"-"}
ax=axs[0]
for m in meths:
    x=np.sort(np.maximum(np.array(res[m]["pos"])*1e3,1e-3)); ax.step(x,np.arange(1,len(x)+1)/len(x),color=COL[m],ls=ls[m],where="post",label=short[m])
ax.axvline(0.1,color="k",ls=":",lw=0.8); ax.set_xscale("log"); ax.set_xlabel("Position error (mm)"); ax.set_ylabel("Cumulative fraction of poses")
ax.set_xlim(5e-4,3e3); ax.set_ylim(-0.02,1.04); ax.set_title("Error distribution"); panel_letter(ax,"a")
ax.legend(loc="lower left",bbox_to_anchor=(0.40,0.06),fontsize=6.5,handlelength=1.6)
ax=axs[1]; mm=[m for m in meths if m!="MLP only"]
bp=ax.boxplot([res[m]["it"] for m in mm],widths=0.55,showfliers=False,patch_artist=True,medianprops=dict(color="k"))
for p,m in zip(bp["boxes"],mm): p.set_facecolor(COL[m]); p.set_alpha(0.75)
ax.set_xticks([1,2,3],["DLS-home","DLS-restart","Hybrid"]); ax.set_ylabel("DLS iterations per pose"); ax.set_title("Iterations to converge")
ax.tick_params(axis="x",which="minor",bottom=False,top=False); panel_letter(ax,"b")
ax=axs[2]
for m in meths:
    x=np.sort(res[m]["ms"]); ax.step(x,np.arange(1,len(x)+1)/len(x),color=COL[m],ls=ls[m],where="post")
ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.set_xlabel("Solve time (ms)"); ax.set_ylabel("Cumulative fraction of poses"); ax.set_ylim(-0.02,1.04); ax.set_title("Computation time")
panel_letter(ax,"c"); fig.tight_layout(); save_fig(fig,"Fig03_ik_comparison",7.2)

# ---------- Fig13 BO (log y) ----------
b = pickle.load(open(CACHE+"bo.pkl","rb")); bt=b["best_traces"]; J0=b["J0"]
# Methods: Fig13_bo_convergence.jpg
# 1. Six PID gains (log10 search box) tuned on the 2-link arm with 1.5 kg payload; objective J = RMSE/RMSE_hand + 0.3 x energy/energy_hand (4 s run).
# 2. Random search, a genetic algorithm (population 8, 5 generations) and GP-EI Bayesian optimisation (8 LHS + 32 EI) each run with 10 seeds x 40 evaluations.
# 3. (a) best-so-far J per evaluation (log y): line = median over the 10 seeds, band = interquartile range; dashed line = hand-tuned gains (J = 1.3).
# 4. (b) final best J of each seed (points) with the median (bar).
fig, axs = plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw=dict(width_ratios=[1.6,1]))
ax=axs[0]; ev=np.arange(1,41); lsb={"Random search":":","Genetic algorithm":"--","Bayesian optimisation (GP-EI)":"-"}
for k,v in bt.items():
    med=np.median(v,0); q1,q3=np.percentile(v,[25,75],0)
    ax.fill_between(ev,q1,q3,color=COL[k],alpha=0.2,lw=0); ax.plot(ev,med,color=COL[k],ls=lsb[k],marker=MK[k],ms=3,markevery=5,label=k)
ax.axhline(J0,color="k",ls="--",lw=0.8); ax.text(39.5,J0*1.04,"hand-tuned PID",ha="right",va="bottom",fontsize=7)
ax.set_yscale("log"); ax.yaxis.set_major_locator(FixedLocator([0.5,1,2,5])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Function evaluations"); ax.set_ylabel("Best objective J so far"); ax.set_xlim(0,41); ax.set_title("Bayesian optimisation converges fastest")
ax.legend(loc="upper right",bbox_to_anchor=(1.0,0.9),fontsize=7); panel_letter(ax,"a")
ax=axs[1]; rngj=np.random.default_rng(0)
for i,k in enumerate(bt):
    y=bt[k][:,-1]; ax.scatter(i+rngj.uniform(-0.12,0.12,len(y)),y,s=14,color=COL[k],marker=MK[k],alpha=0.8,lw=0); ax.plot([i-0.25,i+0.25],[np.median(y)]*2,color="k",lw=1.6)
ax.set_xticks(range(3),["Random","GA","BO"]); ax.tick_params(axis="x",which="minor",bottom=False,top=False); ax.set_xlim(-0.6,2.6)
ax.set_ylabel("Final best J (40 evaluations)"); ax.set_title("Seed-to-seed spread (n = 10)"); panel_letter(ax,"b")
fig.tight_layout(); save_fig(fig,"Fig13_bo_convergence",7.2)

# ---------- Fig09 effect-size forest ----------
st=pickle.load(open(CACHE+"stats.pkl","rb")); t8=st["t8"]
mc=pickle.load(open(CACHE+"mc.pkl","rb")); MC=mc["MC"]
# Methods: Fig09_effect_sizes.jpg
# 1. Paired comparisons of joint RMSE over the 30 Monte Carlo trials. Point = Cliff's delta (share of trial pairs where the first controller has higher RMSE minus the reverse share).
# 2. Bars = 95 % bootstrap interval (2000 paired resamples). p = two-sided Wilcoxon signed-rank, Holm-adjusted over the six comparisons.
# 3. Negative delta = first-named controller more accurate; dotted lines at |delta| = 0.474 mark the conventional "large" threshold.
fig, ax = plt.subplots(figsize=(7.2,2.6)); yy=np.arange(len(t8))[::-1]
lab={"CTC + MLP residual":"CTC+MLP","CTC + GP residual":"CTC+GP","CTC":"CTC","PID":"PID"}
for y,(_,r) in zip(yy,t8.iterrows()):
    a,b_=r["Comparison"].split(" vs "); col=COL[a]
    ax.plot([r["lo"],r["hi"]],[y,y],color=col,lw=2.2,solid_capstyle="butt"); ax.plot(r["d"],y,marker=MK[a],color=col,ms=7,mec="k",mew=0.6)
    ax.text(1.32,y,f"δ = {r['d']:.2f},  p = {r['p_Holm']:.1e}",va="center",fontsize=7)
ax.set_yticks(yy,[f"{lab[c.split(' vs ')[0]]} vs {lab[c.split(' vs ')[1]]}" for c in t8["Comparison"]]); ax.tick_params(axis="y",which="minor",left=False,right=False)
ax.axvline(0,color="k",lw=0.8); [ax.axvline(v,color="0.5",ls=":",lw=0.8) for v in (-0.474,0.474)]
ax.set_xlim(-1.1,1.1); ax.set_ylim(-0.6,len(t8)-0.4); ax.set_xlabel("Cliff's δ for RMSE (negative = first controller better)")
ax.set_title("All six paired differences are large and significant"); fig.subplots_adjust(left=0.2,right=0.76,bottom=0.2,top=0.88)
save_fig(fig,"Fig09_effect_sizes",7.2)

# ---------- Fig14 latency ----------
import pandas as pd
t12=pd.read_csv("tables/Table12_computation.csv"); ik=d
pl=pickle.load(open(CACHE+"plan.pkl","rb"))
# Methods: Fig14_latency_budget.jpg
# 1. Median wall-clock latency of each module (single CPU thread, Python/NumPy), log x; points show the per-query spread where repeated queries exist.
# 2. Control steps: 3000 calls on one robot state; IK: 500 test poses; planning: time to the first path on 60 problems.
# 3. Vertical ticks mark the real-time budget assumed for each module (1 ms control loop, 8 ms IK at 125 Hz, 100 ms re-planning).
fig, ax = plt.subplots(figsize=(7.2,2.8))
mods=["PID","CTC","CTC + MLP residual","CTC + GP residual","Hybrid IK (MLP + DLS)","LS-RRT*"]; budget=[1,1,1,1,8,100]
spreads={"Hybrid IK (MLP + DLS)":np.array(ik["res"]["MLP + DLS (hybrid)"]["ms"]),"LS-RRT*":np.array([x["t_first"] for x in pl["R"]["LS-RRT* (learned sampler)"]])*1e3}
colm={"PID":COL["PID"],"CTC":COL["CTC"],"CTC + MLP residual":COL["CTC + MLP residual"],"CTC + GP residual":COL["CTC + GP residual"],"Hybrid IK (MLP + DLS)":COL["MLP + DLS (hybrid)"],"LS-RRT*":COL["LS-RRT* (learned sampler)"]}
rng=np.random.default_rng(4)
for i,(m,bu) in enumerate(zip(mods,budget)):
    y=len(mods)-1-i; v=float(t12.loc[t12.Module==m,"Median latency (ms)"].iloc[0])
    ax.barh(y,v,height=0.55,color=colm[m],alpha=0.45,edgecolor=colm[m],left=1e-3)
    if m in spreads: s=spreads[m]; s=s[np.isfinite(s)]; ax.scatter(s,y+rng.uniform(-0.18,0.18,len(s)),s=4,color=colm[m],alpha=0.6,lw=0)
    ax.plot([bu,bu],[y-0.38,y+0.38],color="k",lw=1.6); ax.text(v*1.15,y+0.3,f"{v:g} ms",fontsize=6.5,va="bottom")
ax.set_xscale("log"); ax.set_xlim(1e-3,400); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}"))
ax.set_yticks(range(len(mods))[::-1],mods); ax.tick_params(axis="y",which="minor",left=False,right=False)
ax.set_xlabel("Latency (ms), log scale"); ax.set_title("Every learned module fits inside its real-time budget (black ticks)")
fig.tight_layout(); save_fig(fig,"Fig14_latency_budget",7.2)

# ---------- Fig15 radar ----------
# Methods: Fig15_radar_summary.jpg
# 1. Five criteria per controller, each scored as best value / this controller's value (1 = best of the four, smaller is worse), from the Monte Carlo medians,
# 2. the 35-point sensitivity grid (worst-case RMSE), and per-step compute time (headroom = 1 - latency/1 ms, scored relative to the best headroom).
crit=["Median RMSE","Median peak error","Worst-case RMSE\n(grid)","Mechanical\nenergy","Compute\nheadroom"]
ctr=list(MC.keys()); ct=mc["ct_ms"]
raw={c:[np.median(MC[c]["rmse"]),np.median(MC[c]["emax"]),G[c]["rmse"].max(),np.median(MC[c]["energy"])] for c in ctr}
sc={c:[min(raw[x][i] for x in ctr)/raw[c][i] for i in range(4)]+[(1-ct[c])/max(1-ct[x] for x in ctr)] for c in ctr}
for c in ctr: print(c, np.round(sc[c],3))
ang=np.linspace(0,2*np.pi,len(crit),endpoint=False); ang=np.r_[ang,ang[0]]
fig=plt.figure(figsize=(3.5,3.4)); ax=fig.add_subplot(projection="polar")
lsr={"PID":":","CTC":"--","CTC + MLP residual":"-","CTC + GP residual":"-."}
for c in ctr:
    v=np.r_[sc[c],sc[c][0]]; ax.plot(ang,v,color=COL[c],ls=lsr[c],lw=1.4,marker=MK[c],ms=3.5,label=c); ax.fill(ang,v,color=COL[c],alpha=0.06)
ax.set_xticks(ang[:-1],crit,fontsize=7); ax.set_ylim(0,1.05); ax.set_yticks([0.25,0.5,0.75,1.0],["0.25","0.5","0.75","1"],fontsize=6.5)
ax.tick_params(axis="x",pad=6); ax.grid(lw=0.4,color="0.8"); ax.spines["polar"].set_linewidth(0.8)
ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.08),ncol=2,fontsize=6.5)
fig.subplots_adjust(left=0.12,right=0.88,top=0.9,bottom=0.22); save_fig(fig,"Fig15_radar_summary",3.5)