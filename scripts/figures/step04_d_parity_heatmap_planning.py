"""Figure generation step 04 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
import matplotlib.colors as mcolors
# ---------- Fig05 fix ----------
rs=pickle.load(open(CACHE+"resid.pkl","rb")); Rh=rs["Rh"]; ra=rs["resid_acc"]
# Methods: Fig05_residual_parity.jpg
# 1. Residual torque = applied torque minus the nominal-model torque at the measured acceleration, from 24 000 excitation samples (1.5 kg payload).
# 2. 2000 samples were held out; MLP (trained on 22 000) and GP (trained on 800) predictions are plotted against the held-out values per joint.
# 3. GP panels show every 10th held-out point with its 95 % predictive interval (±1.96 sd) as a vertical bar; dashed line = perfect prediction.
fig, axs = plt.subplots(2,2,figsize=(7.2,5.6))
for j in range(2):
    s=slice(None,None,10); hi_=np.r_[Rh[:,j],rs["ml_mu"][:,j],rs["gp_mu"][s,j]+1.96*rs["gp_sd"][s,j],rs["gp_mu"][s,j]-1.96*rs["gp_sd"][s,j]]
    lim=np.array([hi_.min(),hi_.max()]); lim=lim+np.array([-1,1])*0.05*np.ptp(lim)
    ax=axs[j,0]; ax.scatter(Rh[:,j],rs["ml_mu"][:,j],s=4,color=COL["CTC + MLP residual"],alpha=0.4,lw=0)
    ax.plot(lim,lim,"k--",lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.text(0.04,0.95,f"R² = {ra['mlp_r2'][j]:.4f}\nRMSE = {ra['mlp_rmse'][j]:.3f} N·m",transform=ax.transAxes,va="top",fontsize=7)
    ax.set_title(f"MLP, joint {j+1}"); ax.set_xlabel("Measured residual torque (N·m)"); ax.set_ylabel("Predicted (N·m)")
    ax=axs[j,1]
    ax.errorbar(Rh[s,j],rs["gp_mu"][s,j],yerr=1.96*rs["gp_sd"][s,j],fmt="o",ms=2,color=COL["CTC + GP residual"],ecolor=COL["CTC + GP residual"],elinewidth=0.5,alpha=0.6,capsize=0)
    ax.plot(lim,lim,"k--",lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.text(0.04,0.95,f"R² = {ra['gp_r2'][j]:.4f}\nRMSE = {ra['gp_rmse'][j]:.3f} N·m\n95 % coverage = {100*ra['cover95'][j]:.1f} %",transform=ax.transAxes,va="top",fontsize=7)
    ax.set_title(f"GP with 95 % interval, joint {j+1}"); ax.set_xlabel("Measured residual torque (N·m)"); ax.set_ylabel("Predicted (N·m)")
for a,l in zip(axs.ravel(),"abcd"): panel_letter(a,l)
fig.tight_layout(); save_fig(fig,"Fig05_residual_parity",7.2)

# ---------- Fig07 fix ----------
g=pickle.load(open(CACHE+"grid.pkl","rb")); G=g["GRID"]; pg=g["pg"]; sg=g["sg"]
# Methods: Fig07_robustness_heatmap.jpg
# 1. Deterministic sweep: tip payload 0–3 kg (step 0.5) x trajectory speed scale 0.5–1.5 (step 0.25), nominal friction, 8 s per run, metrics after 1 s.
# 2. Cell values: joint RMSE in mrad for CTC (a) and CTC + MLP residual (b); log colour scale shared by (a) and (b).
# 3. (c) ratio of CTC + MLP to CTC RMSE (diverging map centred on 1 = no change). The residual model was trained only at 1.5 kg (outlined row).
fig = plt.figure(figsize=(7.2,3.1))
gs = fig.add_gridspec(1,5,width_ratios=[1,1,0.07,1,0.07],wspace=0.18,left=0.08,right=0.92,bottom=0.16,top=0.88)
axs=[fig.add_subplot(gs[0]),fig.add_subplot(gs[1]),fig.add_subplot(gs[3])]; cax1=fig.add_subplot(gs[2]); cax2=fig.add_subplot(gs[4])
norm=mcolors.LogNorm(vmin=1,vmax=200)
for ax,c in [(axs[0],"CTC"),(axs[1],"CTC + MLP residual")]:
    Z=G[c]["rmse"]*1e3; im=ax.imshow(Z,origin="lower",cmap="viridis",norm=norm,aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j,i,f"{Z[i,j]:.0f}" if Z[i,j]>=10 else f"{Z[i,j]:.1f}",ha="center",va="center",fontsize=6.5,color="white" if Z[i,j]<40 else "black")
    ax.set_title(c)
cb=fig.colorbar(im,cax=cax1); cb.set_label("RMSE (mrad)",labelpad=1)
ratio=G["CTC + MLP residual"]["rmse"]/G["CTC"]["rmse"]
im2=axs[2].imshow(ratio,origin="lower",cmap="RdBu_r",norm=mcolors.TwoSlopeNorm(vcenter=1.0,vmin=0.0,vmax=2.0),aspect="auto")
for i in range(ratio.shape[0]):
    for j in range(ratio.shape[1]): axs[2].text(j,i,f"{ratio[i,j]:.2f}",ha="center",va="center",fontsize=6.5,color="white" if ratio[i,j]<0.3 else "black")
axs[2].set_title("RMSE ratio (b)/(a)"); cb2=fig.colorbar(im2,cax=cax2); cb2.set_label("Ratio (1 = no change)",labelpad=1); cb2.set_ticks([0,0.5,1,1.5,2])
for i,ax in enumerate(axs):
    ax.set_xticks(range(len(sg)),[f"{s:g}" for s in sg]); ax.set_yticks(range(len(pg)),[f"{p:g}" for p in pg] if i==0 else [])
    ax.minorticks_off(); ax.tick_params(top=False,right=False,direction="out"); ax.set_xlabel("Speed scale")
    ax.add_patch(matplotlib.patches.Rectangle((-0.5,2.5),len(sg),1,fill=False,ec="k",lw=1.2))
axs[0].set_ylabel("Payload (kg)")
for a,l in zip(axs,"abc"): panel_letter(a,l,dx=-0.12 if l!="a" else -0.3)
save_fig(fig,"Fig07_robustness_heatmap",7.2)

# ---------- planning ----------
pl=pickle.load(open(CACHE+"plan.pkl","rb")); R=pl["R"]; ORC=pl["ORC"]; EX=pl["EX"]; NM=list(R.keys())
PS={"RRT":"RRT","PRM":"PRM","RRT*":"RRT*","LS-RRT* (learned sampler)":"LS-RRT*"}; LSt={"RRT":":","PRM":"--","RRT*":"-.","LS-RRT* (learned sampler)":"-"}
# Methods: Fig10_planning_scene.jpg
# 1. One of the 60 oracle-feasible test problems: planar 2-link arm (0.45 m + 0.35 m, 3 cm link radius) among 3 fixed and 2 random circular obstacles.
# 2. (a) workspace: obstacles, and arm postures sampled along the LS-RRT* path (light to dark = start to goal).
# 3. (b) configuration space (joint 1 x joint 2): grey = colliding configurations (241 x 241 grid), paths of the four planners from one shared random seed.
fig, axs = plt.subplots(1,2,figsize=(7.2,3.4),gridspec_kw=dict(width_ratios=[1,1.05]))
ax=axs[0]; th=np.linspace(0,2*np.pi,100)
for i,(x,y,r) in enumerate(EX["obs"]):
    ax.fill(x+r*np.cos(th),y+r*np.sin(th),color="0.35" if i<3 else "0.65",lw=0)
P=EX["paths"]["LS-RRT* (learned sampler)"]; dense=np.vstack([P[j]+np.linspace(0,1,8)[:-1,None]*(P[j+1]-P[j]) for j in range(len(P)-1)]+[P[-1:]])
idx=np.linspace(0,len(dense)-1,9).astype(int); cm=plt.cm.Oranges(np.linspace(0.35,1,len(idx)))
for c_,q in zip(cm,dense[idx]):
    e=np.array([0.45*np.cos(q[0]),0.45*np.sin(q[0])]); w=e+0.35*np.array([np.cos(q[0]+q[1]),np.sin(q[0]+q[1])])
    ax.plot([0,e[0],w[0]],[0,e[1],w[1]],"-",color=c_,lw=2.2,solid_capstyle="round"); ax.plot(*w,"o",color=c_,ms=2.5)
ax.plot(0,0,"ks",ms=5); ax.set_aspect("equal"); ax.set_xlim(-0.85,0.85); ax.set_ylim(-0.85,0.85)
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("Workspace: LS-RRT* motion")
ax.text(0.02,0.02,"dark grey: fixed cell objects\nlight grey: random objects",transform=ax.transAxes,fontsize=6.5,va="bottom")
ax=axs[1]; qq=pl["qq"]
ax.imshow(pl["occ"].T,origin="lower",extent=[qq[0],qq[-1],qq[0],qq[-1]],cmap=mcolors.ListedColormap(["white","0.75"]),aspect="auto")
for k in NM:
    p=EX["paths"][k]; ax.plot(p[:,0],p[:,1],color=COL[k],ls=LSt[k],lw=1.5,label=PS[k])
ax.plot(*EX["s"],"o",color="k",ms=5); ax.plot(*EX["g"],"*",color="k",ms=9)
ax.text(EX["s"][0]+0.12,EX["s"][1],"start",fontsize=7,va="center"); ax.text(EX["g"][0]+0.15,EX["g"][1],"goal",fontsize=7,va="center")
ax.set_xlabel("Joint 1, q₁ (rad)"); ax.set_ylabel("Joint 2, q₂ (rad)"); ax.set_title("Configuration space and planned paths")
ax.legend(loc="lower left",fontsize=7,framealpha=1,frameon=True,edgecolor="none")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout(); save_fig(fig,"Fig10_planning_scene",7.2)

# Methods: Fig11_planning_metrics.jpg
# 1. 60 oracle-feasible problems; each planner run once per problem with the same seed. Oracle = PRM with 2000 nodes, k = 15.
# 2. (a) path length divided by the oracle's (points = problems, box = median/IQR); failed runs (one PRM, one LS-RRT*) omitted.
# 3. (b) empirical CDF of wall-clock time to the first feasible path (log x); (c) median collision-check count (log y), bars with problem-level points.
fig, axs = plt.subplots(1,3,figsize=(7.2,2.8)); rng=np.random.default_rng(3)
ax=axs[0]; Y=[np.array([x["cost"] for x in R[k]])/ORC for k in NM]; Y=[y[np.isfinite(y)] for y in Y]
bp=ax.boxplot(Y,positions=range(4),widths=0.5,showfliers=False,patch_artist=True,medianprops=dict(color="k"))
for p,k in zip(bp["boxes"],NM): p.set_facecolor("none"); p.set_edgecolor(COL[k]); p.set_linewidth(1.2)
for i,k in enumerate(NM): ax.scatter(i+rng.uniform(-0.13,0.13,len(Y[i])),Y[i],s=7,color=COL[k],marker=MK[k],alpha=0.7,lw=0)
ax.axhline(1,color="k",ls=":",lw=0.8); ax.set_xticks(range(4),[PS[k] for k in NM]); ax.tick_params(axis="x",which="minor",bottom=False,top=False)
ax.set_ylabel("Path length / oracle"); ax.set_title("Path quality"); ax.text(3.45,1.003,"oracle",fontsize=6.5,ha="right",va="bottom")
ax=axs[1]
for k in NM:
    x=np.sort(np.array([v["t_first"] for v in R[k]])*1e3); x=x[np.isfinite(x)]; ax.step(x,np.arange(1,len(x)+1)/len(R[k]),where="post",color=COL[k],ls=LSt[k],label=PS[k])
ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.set_xlabel("Time to first path (ms)"); ax.set_ylabel("Fraction of problems solved")
ax.set_ylim(-0.02,1.04); ax.set_title("Planning latency"); ax.legend(loc="upper left",fontsize=6.5)
ax=axs[2]
for i,k in enumerate(NM):
    ch=np.array([v["checks"] for v in R[k]]); ax.bar(i,np.median(ch),width=0.6,color=COL[k],alpha=0.35,edgecolor=COL[k])
    ax.scatter(i+rng.uniform(-0.15,0.15,len(ch)),ch,s=5,color=COL[k],marker=MK[k],alpha=0.7,lw=0)
ax.set_yscale("log"); ax.yaxis.set_major_locator(FixedLocator([100,1000,1e4,1e5])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v/1000:g}k" if v>=1000 else f"{v:g}"))
ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(80,2e5)
ax.set_xticks(range(4),[PS[k] for k in NM]); ax.tick_params(axis="x",which="minor",bottom=False,top=False); ax.set_ylabel("Collision checks per query"); ax.set_title("Computational effort")
for a,l in zip(axs,"abc"): panel_letter(a,l)
fig.tight_layout(); save_fig(fig,"Fig11_planning_metrics",7.2)

# Methods: Fig12_planning_convergence.jpg
# 1. Anytime behaviour of RRT* and LS-RRT* on the 60 problems: best path length (divided by the oracle's) recorded after every iteration, 1500 iterations.
# 2. (a) fraction of problems with a feasible path vs iteration; (b) median normalised cost over problems already solved, band = interquartile range.
H={k:np.array(v)/ORC[:,None] for k,v in pl["HIST"].items()}; it=np.arange(1,1501)
fig, axs = plt.subplots(1,2,figsize=(7.2,2.8))
for k,v in H.items():
    axs[0].plot(it,np.isfinite(v).mean(0),color=COL[k],ls=LSt[k],label=PS[k])
    vv=np.where(np.isfinite(v),v,np.nan); med=np.nanmedian(vv,0); q1=np.nanpercentile(vv,25,0); q3=np.nanpercentile(vv,75,0)
    axs[1].fill_between(it,q1,q3,color=COL[k],alpha=0.18,lw=0); axs[1].plot(it,med,color=COL[k],ls=LSt[k],label=PS[k])
axs[0].set_xscale("log"); axs[0].set_xlabel("Iteration"); axs[0].set_ylabel("Fraction of problems solved"); axs[0].set_title("Learned sampling finds paths earlier")
axs[0].xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); axs[0].legend(loc="lower right"); axs[0].set_ylim(-0.02,1.04)
axs[1].set_xscale("log"); axs[1].set_xlabel("Iteration"); axs[1].set_ylabel("Path length / oracle"); axs[1].set_title("Cost converges below the oracle")
axs[1].xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); axs[1].axhline(1,color="k",ls=":",lw=0.8); axs[1].legend(loc="upper right"); axs[1].set_xlim(10,1500)
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout(); save_fig(fig,"Fig12_planning_convergence",7.2)
print("min iteration with any success:", {k:int(np.argmax(np.isfinite(v).any(0))) for k,v in H.items()})