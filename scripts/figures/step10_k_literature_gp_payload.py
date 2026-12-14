"""Figure generation step 10 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
import json, re, collections
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
B=json.load(open(CACHE+"biblio.json")); cand=json.load(open(CACHE+"cand.json"))
G={"Inverse kinematics":"ik_nn ik_learn ik_num ik_opt".split(),
   "Dynamics learning and control":"gp_dyn model_learn residual ctc_nn adaptive_nn pinn gp_sparse mpc_learn".split(),
   "Friction, identification, calibration":"friction dyn_id calib".split(),
   "Motion planning":"sbp_learn mp_nn rrt mp_review collision".split(),
   "Controller tuning and optimization":"bo_ctrl pid_opt ga_tuning traj_opt".split(),
   "Robot learning, deployment, safety":"rl_robot rl_survey ind_ml i40 dl_robot sim2real safe_learn dtwin hrc".split(),
   "Statistics and software":["stats"]}
seedgrp={"10.1109/tsmc.1986.289285":"Inverse kinematics","10.1115/1.3143764":"Inverse kinematics","10.1109/70.585902":"Inverse kinematics","10.1016/j.gmod.2011.05.003":"Inverse kinematics","10.1115/1.4011045":"Inverse kinematics",
 "10.1115/1.3149599":"Dynamics learning and control","10.1177/027836498700600303":"Dynamics learning and control","10.1109/72.485674":"Dynamics learning and control","10.1109/tcyb.2015.2411285":"Dynamics learning and control",
 "10.1007/s10339-011-0404-1":"Dynamics learning and control","10.1163/016918609x12529286896877":"Dynamics learning and control","10.1023/a:1006511328852":"Dynamics learning and control","10.1162/089976605774320557":"Dynamics learning and control",
 "10.1109/tpami.2013.218":"Dynamics learning and control","10.1177/02783649231169492":"Dynamics learning and control","10.1002/gamm.202100009":"Dynamics learning and control","10.1126/scirobotics.adt1497":"Dynamics learning and control",
 "10.1016/0005-1098(94)90209-7":"Friction, identification, calibration","10.1109/70.631234":"Friction, identification, calibration",
 "10.1177/0278364911406761":"Motion planning","10.1109/70.508439":"Motion planning","10.1177/02783640122067453":"Motion planning","10.1177/0278364915577958":"Motion planning","10.1177/0278364919890396":"Motion planning",
 "10.1177/0278364913488805":"Motion planning","10.1177/0278364914528132":"Motion planning","10.1109/tro.2020.3006716":"Motion planning","10.1109/access.2014.2302442":"Motion planning",
 "10.1023/a:1008306431147":"Controller tuning and optimization","10.1109/jproc.2015.2494218":"Controller tuning and optimization","10.1007/s10472-015-9463-9":"Controller tuning and optimization","10.1007/s10994-021-06019-1":"Controller tuning and optimization","10.1080/00401706.1979.10489755":"Controller tuning and optimization",
 "10.1037/0033-2909.114.3.494":"Statistics and software","10.1080/01621459.1937.10503522":"Statistics and software","10.2307/3001968":"Statistics and software","10.1080/01621459.1952.10483441":"Statistics and software","10.1214/aoms/1177730491":"Statistics and software",
 "10.1214/aos/1176344552":"Statistics and software","10.3102/10769986025002101":"Statistics and software","10.2105/ajph.86.5.726":"Statistics and software","10.1038/s41586-020-2649-2":"Statistics and software","10.1038/s41592-019-0686-2":"Statistics and software"}
t2g={t:g for g,ts in G.items() for t in ts}
grp={}
for d in B:
    if d in seedgrp: grp[d]=seedgrp[d]
    elif d in cand: grp[d]=t2g[cand[d]["topic"]]
    else: grp[d]="Robot learning, deployment, safety"
per=lambda y: "≤1999" if y<2000 else "2000–09" if y<2010 else "2010–14" if y<2015 else "2015–19" if y<2020 else "2020–24" if y<2025 else "2025–26"
P=["≤1999","2000–09","2010–14","2015–19","2020–24","2025–26"]
C=collections.Counter(per(B[d]["year"]) for d in B); GC=collections.Counter(grp.values())
print(C, GC, sum(C.values()))
json.dump(grp,open(CACHE+"ref_groups.json","w"))
# Methods: figures_v2/Fig00_literature_landscape.jpg
# 1. Input: the 180 references of the article with year and DOI from their Crossref records; each assigned by the authors to one thematic group of Section 2.
# 2. (a) count per publication period; (b) count per thematic group, stacked by period (same colours as a). Counts are exact (no estimation).
cols=plt.cm.viridis(np.linspace(0.1,0.9,len(P)))
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0),gridspec_kw=dict(width_ratios=[1,1.7],wspace=0.75))
ax=axs[0]; v=[C[p] for p in P]
bars=ax.bar(range(len(P)),v,color=cols,edgecolor="k",lw=0.5)
for i,x in enumerate(v): ax.text(i,x+1.5,str(x),ha="center",fontsize=7)
ax.set_xticks(range(len(P)),P,rotation=40,ha="right"); ax.tick_params(axis="x",which="minor",bottom=False,top=False)
ax.set_ylabel("Cited articles"); ax.set_ylim(0,max(v)*1.15); ax.set_title(f"By period (n = {len(B)})"); panel_letter(ax,"a",dx=-0.3)
ax=axs[1]; gs=list(G.keys())[::-1]; left=np.zeros(len(gs))
for p,c in zip(P,cols):
    w=np.array([sum(1 for d in B if grp[d]==g and per(B[d]["year"])==p) for g in gs]); ax.barh(range(len(gs)),w,left=left,color=c,edgecolor="k",lw=0.4,label=p); left+=w
for i,t in enumerate(left): ax.text(t+0.8,i,str(int(t)),va="center",fontsize=7)
ax.set_yticks(range(len(gs)),gs); ax.tick_params(axis="y",which="minor",left=False,right=False); ax.set_xlabel("Cited articles"); ax.set_xlim(0,max(left)*1.15)
ax.set_title("By thematic group"); ax.legend(loc="lower right",fontsize=6.5,title="Period",title_fontsize=6.5); panel_letter(ax,"b",dx=-0.62)
save_fig(fig,"../figures_v2/Fig00_literature_landscape",7.2)

# ---- fix FigN1 labels ----
rs=pickle.load(open(CACHE+"resid.pkl","rb")); ra=rs["resid_acc"]
ls=[np.array([float(x) for x in re.search(r"length_scale=\[([^\]]+)\]",k).group(1).split(",")]) for k in ra["gp_kernels"]]
# Methods: figures_v2/FigN1_gp_relevance_errors.jpg
# 1. (a) ARD relevance = 1 / fitted length-scale of each standardised input of the two GP residual models (one per joint), from the final fit on 800 samples.
# 2.     Inputs: joint angles q1, q2, velocities q̇1, q̇2 and accelerations q̈1, q̈2; values above 0.5 are printed.
# 3. (b) empirical CDF of the absolute residual-torque prediction error on the 2000 held-out samples, MLP vs GP, both joints (log x).
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1,1.1]))
ax=axs[0]; names=["q₁","q₂","q̇₁","q̇₂","q̈₁","q̈₂"]; x=np.arange(6); w=0.38
ax.bar(x-w/2,1/ls[0],w,color="#D55E00",edgecolor="k",lw=0.5,label="GP, joint 1")
ax.bar(x+w/2,1/ls[1],w,color="#56B4E9",edgecolor="k",lw=0.5,hatch="///",label="GP, joint 2")
for xi,v in list(zip(x-w/2,1/ls[0]))+list(zip(x+w/2,1/ls[1])):
    if v>0.5: ax.text(xi,v+0.04,f"{v:.2f}",ha="center",fontsize=7)
ax.set_xticks(x,names); ax.tick_params(axis="x",which="minor",bottom=False,top=False); ax.set_ylabel("ARD relevance, 1/ℓ"); ax.set_ylim(0,2.4)
ax.set_title("Velocity inputs dominate the residual"); ax.legend(loc="upper right"); panel_letter(ax,"a")
ax=axs[1]; Rh=rs["Rh"]
for mu,lab,col,lsty in [(rs["ml_mu"],"MLP","#E69F00","-"),(rs["gp_mu"],"GP","#D55E00","--")]:
    for j,lw in [(0,1.5),(1,0.9)]:
        e=np.sort(np.maximum(np.abs(Rh[:,j]-mu[:,j]),1e-4)); ax.step(e,np.arange(1,len(e)+1)/len(e),where="post",color=col,ls=lsty,lw=lw,label=f"{lab}, joint {j+1}")
ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.set_xlabel("Absolute torque error (N·m)"); ax.set_ylabel("Cumulative fraction")
ax.set_xlim(5e-5,10); ax.set_ylim(-0.02,1.03); ax.set_title("Held-out error distribution"); ax.legend(loc="upper left",fontsize=6.5); panel_letter(ax,"b")
fig.tight_layout(); save_fig(fig,"../figures_v2/FigN1_gp_relevance_errors",7.2)

# ---- fix FigN2 legend ----
from scipy import stats
mc=pickle.load(open(CACHE+"mc.pkl","rb")); MC=mc["MC"]; ctr=list(MC.keys())
# Methods: figures_v2/FigN2_payload_sensitivity.jpg
# 1. The 30 paired Monte Carlo trials (payload U(1,2) kg, friction x U(0.8,1.2), speed x U(0.8,1.2)); x = trial payload or speed scale, y = joint RMSE (log).
# 2. Lines: least-squares fit of log10(RMSE) on the x variable per controller; Spearman rho per controller in the shared legend.
fig,axs=plt.subplots(1,2,figsize=(7.2,3.2),sharey=True)
short={"PID":"PID","CTC":"CTC","CTC + MLP residual":"CTC+MLP","CTC + GP residual":"CTC+GP"}
for ax,xv,xl in [(axs[0],mc["mp"],"Payload (kg)"),(axs[1],mc["sp"],"Speed scale")]:
    for c in ctr:
        y=MC[c]["rmse"]*1e3; rho=stats.spearmanr(xv,y).statistic
        ax.scatter(xv,y,s=12,color=COL[c],marker=MK[c],alpha=0.8,lw=0)
        b=np.polyfit(xv,np.log10(y),1); xx=np.linspace(xv.min(),xv.max(),10); ax.plot(xx,10**np.polyval(b,xx),color=COL[c],lw=1.1,label=f"{short[c]}: ρ = {rho:.2f}")
    ax.set_yscale("log"); ax.set_xlabel(xl); ax.yaxis.set_major_locator(FixedLocator([2,5,10,20,50,100])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(1.8,120); ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2,fontsize=6.5)
axs[0].set_ylabel("RMSE (mrad)"); axs[0].set_title("RMSE against payload (n = 30)"); axs[1].set_title("RMSE against speed (n = 30)")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b",dx=-0.05); fig.tight_layout(); save_fig(fig,"../figures_v2/FigN2_payload_sensitivity",7.2)