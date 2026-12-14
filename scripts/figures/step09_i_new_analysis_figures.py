"""Figure generation step 09 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
import re
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
rs=pickle.load(open(CACHE+"resid.pkl","rb")); ra=rs["resid_acc"]
ls=[np.array([float(x) for x in re.search(r"length_scale=\[([^\]]+)\]",k).group(1).split(",")]) for k in ra["gp_kernels"]]
print(ls)
# Methods: figures_v2/FigN1_gp_relevance_errors.jpg
# 1. (a) ARD relevance = 1 / fitted length-scale of each standardised input of the two GP residual models (one per joint), from the final fit on 800 samples.
# 2.     Inputs: joint angles q1, q2, velocities q̇1, q̇2 and accelerations q̈1, q̈2.
# 3. (b) empirical CDF of the absolute residual-torque prediction error on the 2000 held-out samples, MLP vs GP, both joints (log x).
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1,1.1]))
ax=axs[0]; names=["q₁","q₂","q̇₁","q̇₂","q̈₁","q̈₂"]; x=np.arange(6); w=0.38
ax.bar(x-w/2,1/ls[0],w,color="#D55E00",edgecolor="k",lw=0.5,label="GP, joint 1")
ax.bar(x+w/2,1/ls[1],w,color="#56B4E9",edgecolor="k",lw=0.5,hatch="///",label="GP, joint 2")
for xi,v in zip(x-w/2,1/ls[0]): ax.text(xi,v+0.03,f"{v:.2f}",ha="center",fontsize=6.5)
for xi,v in zip(x+w/2,1/ls[1]): ax.text(xi,v+0.03,f"{v:.2f}",ha="center",fontsize=6.5)
ax.set_xticks(x,names); ax.tick_params(axis="x",which="minor",bottom=False,top=False); ax.set_ylabel("ARD relevance, 1/ℓ"); ax.set_ylim(0,2.4)
ax.set_title("Velocity inputs dominate the residual"); ax.legend(loc="upper right"); panel_letter(ax,"a")
ax=axs[1]; Rh=rs["Rh"]
for mu,lab,col,lsty in [(rs["ml_mu"],"MLP","#E69F00","-"),(rs["gp_mu"],"GP","#D55E00","--")]:
    for j,lw in [(0,1.5),(1,0.9)]:
        e=np.sort(np.abs(Rh[:,j]-mu[:,j])); ax.step(e,np.arange(1,len(e)+1)/len(e),where="post",color=col,ls=lsty,lw=lw,label=f"{lab}, joint {j+1}")
ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.set_xlabel("Absolute torque error (N·m)"); ax.set_ylabel("Cumulative fraction")
ax.set_xlim(1e-3,5); ax.set_ylim(-0.02,1.03); ax.set_title("Held-out error distribution"); ax.legend(loc="upper left",fontsize=6.5); panel_letter(ax,"b")
for j,(m,g_) in enumerate(zip(np.median(np.abs(Rh-rs["ml_mu"]),0),np.median(np.abs(Rh-rs["gp_mu"]),0))): print("joint",j+1,"median |err| MLP %.3f GP %.3f"%(m,g_))
print("P95 MLP",np.percentile(np.abs(Rh-rs["ml_mu"]),95,0),"GP",np.percentile(np.abs(Rh-rs["gp_mu"]),95,0))
fig.tight_layout(); save_fig(fig,"../figures_v2/FigN1_gp_relevance_errors",7.2)

mc=pickle.load(open(CACHE+"mc.pkl","rb")); MC=mc["MC"]; ctr=list(MC.keys())
# Methods: figures_v2/FigN2_payload_sensitivity.jpg
# 1. The 30 paired Monte Carlo trials (payload U(1,2) kg, friction x U(0.8,1.2), speed x U(0.8,1.2)); x = trial payload, y = joint RMSE (log).
# 2. Lines: least-squares fit of log10(RMSE) on payload per controller; slope and Spearman rho printed in the legend. (b) same against speed scale.
from scipy import stats
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True,gridspec_kw=dict(wspace=0.06))
short={"PID":"PID","CTC":"CTC","CTC + MLP residual":"CTC+MLP","CTC + GP residual":"CTC+GP"}
for ax,xv,xl in [(axs[0],mc["mp"],"Payload (kg)"),(axs[1],mc["sp"],"Speed scale")]:
    for c in ctr:
        y=MC[c]["rmse"]*1e3; rho=stats.spearmanr(xv,y)
        ax.scatter(xv,y,s=12,color=COL[c],marker=MK[c],alpha=0.8,lw=0)
        b=np.polyfit(xv,np.log10(y),1); xx=np.linspace(xv.min(),xv.max(),10); ax.plot(xx,10**np.polyval(b,xx),color=COL[c],lw=1.1,label=f"{short[c]} (ρ = {rho.statistic:.2f})")
        print(xl,c,"rho %.2f p %.3g"%(rho.statistic,rho.pvalue))
    ax.set_yscale("log"); ax.set_xlabel(xl); ax.yaxis.set_major_locator(FixedLocator([2,5,10,20,50,100])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="center right",fontsize=6.3,bbox_to_anchor=(1.0,0.45)); ax.set_ylim(1.8,120)
axs[0].set_ylabel("RMSE (mrad)"); axs[0].set_title("RMSE against payload (n = 30)"); axs[1].set_title("RMSE against speed (n = 30)")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b",dx=-0.05); save_fig(fig,"../figures_v2/FigN2_payload_sensitivity",7.2)

pl=pickle.load(open(CACHE+"plan.pkl","rb")); R=pl["R"]
# Methods: figures_v2/FigN3_planning_paired.jpg
# 1. Per-problem comparison of LS-RRT* with RRT* on the 59 problems both solved (same seed): (a) time to first path, (b) iterations to first path, log-log.
# 2. Dashed line = equal performance; points below it favour LS-RRT*. Counts of problems on each side are printed in each panel.
a=np.array([x["t_first"] for x in R["LS-RRT* (learned sampler)"]])*1e3; b=np.array([x["t_first"] for x in R["RRT*"]])*1e3
ia=np.array([x["it_first"] for x in R["LS-RRT* (learned sampler)"]])+1; ib=np.array([x["it_first"] for x in R["RRT*"]])+1
m=np.isfinite(a)&np.isfinite(b)
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0))
for ax,(u,v,lab) in zip(axs,[(b[m],a[m],"time to first path (ms)"),(ib[m],ia[m],"iterations to first path")]):
    ax.scatter(u,v,s=16,color="#D55E00",marker="D",alpha=0.75,edgecolor="k",lw=0.3)
    lo,hi=min(u.min(),v.min())*0.7,max(u.max(),v.max())*1.4; ax.plot([lo,hi],[lo,hi],"k--",lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect("equal")
    for a_ in (ax.xaxis,ax.yaxis): a_.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}"))
    nb=(v<u).sum(); na=(v>u).sum(); ne=(v==u).sum()
    ax.text(0.97,0.04,f"LS-RRT* faster: {nb}\nRRT* faster: {na}\nties: {ne}",transform=ax.transAxes,ha="right",va="bottom",fontsize=7)
    ax.set_xlabel("RRT*, "+lab); ax.set_ylabel("LS-RRT*, "+lab); print(lab,nb,na,ne)
axs[0].set_title("Paired first-solution time (n = %d)"%m.sum()); axs[1].set_title("Paired first-solution iterations")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout(); save_fig(fig,"../figures_v2/FigN3_planning_paired",7.2)