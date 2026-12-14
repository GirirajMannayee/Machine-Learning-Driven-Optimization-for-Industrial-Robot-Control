"""Figure generation step 07 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
import matplotlib.colors as mcolors
pl=pickle.load(open(CACHE+"plan.pkl","rb")); R=pl["R"]; ORC=pl["ORC"]; EX=pl["EX"]; NM=list(R.keys())
mc=pickle.load(open(CACHE+"mc.pkl","rb")); MC=mc["MC"]; g=pickle.load(open(CACHE+"grid.pkl","rb")); G=g["GRID"]
PS={"RRT":"RRT","PRM":"PRM","RRT*":"RRT*","LS-RRT* (learned sampler)":"LS-RRT*"}; LSt={"RRT":":","PRM":"--","RRT*":"-.","LS-RRT* (learned sampler)":"-"}
# Methods: Fig10_planning_scene.jpg
# 1. One of the 60 oracle-feasible test problems: planar 2-link arm (0.45 m + 0.35 m, 3 cm link radius) among 3 fixed and 2 random circular obstacles.
# 2. (a) workspace: obstacles, and arm postures sampled along the LS-RRT* path (light to dark = start to goal).
# 3. (b) configuration space (joint 1 x joint 2): grey = colliding configurations (241 x 241 grid), paths of the four planners from one shared random seed.
fig, axs = plt.subplots(1,2,figsize=(7.2,3.4),gridspec_kw=dict(width_ratios=[1,1.05]))
ax=axs[0]; th=np.linspace(0,2*np.pi,100)
for i,(x,y,r) in enumerate(EX["obs"]): ax.fill(x+r*np.cos(th),y+r*np.sin(th),color="0.35" if i<3 else "0.65",lw=0)
P=EX["paths"]["LS-RRT* (learned sampler)"]; dense=np.vstack([P[j]+np.linspace(0,1,8)[:-1,None]*(P[j+1]-P[j]) for j in range(len(P)-1)]+[P[-1:]])
idx=np.linspace(0,len(dense)-1,9).astype(int); cm=plt.cm.Oranges(np.linspace(0.35,1,len(idx)))
for c_,q in zip(cm,dense[idx]):
    e=np.array([0.45*np.cos(q[0]),0.45*np.sin(q[0])]); w=e+0.35*np.array([np.cos(q[0]+q[1]),np.sin(q[0]+q[1])])
    ax.plot([0,e[0],w[0]],[0,e[1],w[1]],"-",color=c_,lw=2.2,solid_capstyle="round"); ax.plot(*w,"o",color=c_,ms=2.5)
ax.plot(0,0,"ks",ms=5); ax.set_aspect("equal"); ax.set_xlim(-0.85,0.85); ax.set_ylim(-0.85,0.85)
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("Workspace: LS-RRT* motion")
ax.text(0.04,0.05,"dark grey: fixed cell objects\nlight grey: random objects",transform=ax.transAxes,fontsize=6.5,va="bottom")
ax=axs[1]; qq=pl["qq"]
ax.imshow(pl["occ"].T,origin="lower",extent=[qq[0],qq[-1],qq[0],qq[-1]],cmap=mcolors.ListedColormap(["white","0.75"]),aspect="auto")
for k in NM: p=EX["paths"][k]; ax.plot(p[:,0],p[:,1],color=COL[k],ls=LSt[k],lw=1.5,label=PS[k])
ax.plot(*EX["s"],"o",color="k",ms=5); ax.plot(*EX["g"],"*",color="k",ms=9)
ax.text(EX["s"][0]+0.12,EX["s"][1],"start",fontsize=7,va="center"); ax.text(EX["g"][0]+0.15,EX["g"][1],"goal",fontsize=7,va="center")
ax.set_xlabel("Joint 1, q₁ (rad)"); ax.set_ylabel("Joint 2, q₂ (rad)"); ax.set_title("Configuration space and planned paths")
ax.legend(loc="lower left",fontsize=7,framealpha=1,frameon=True,edgecolor="none")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout(); save_fig(fig,"Fig10_planning_scene",7.2)

# Methods: Fig11_planning_metrics.jpg
# 1. 60 oracle-feasible problems; each planner run once per problem with the same seed. Oracle = PRM with 2000 nodes, k = 15 (dotted line in a).
# 2. (a) path length divided by the oracle's (points = problems, box = median/IQR); failed runs (one PRM, one LS-RRT*) omitted.
# 3. (b) empirical CDF of wall-clock time to the first feasible path (log x); (c) median collision-check count (bar, log y) with problem-level points.
fig, axs = plt.subplots(1,3,figsize=(7.2,2.8)); rng=np.random.default_rng(3)
ax=axs[0]; Y=[np.array([x["cost"] for x in R[k]])/ORC for k in NM]; Y=[y[np.isfinite(y)] for y in Y]
bp=ax.boxplot(Y,positions=range(4),widths=0.5,showfliers=False,patch_artist=True,medianprops=dict(color="k"))
for p,k in zip(bp["boxes"],NM): p.set_facecolor("none"); p.set_edgecolor(COL[k]); p.set_linewidth(1.2)
for i,k in enumerate(NM): ax.scatter(i+rng.uniform(-0.13,0.13,len(Y[i])),Y[i],s=7,color=COL[k],marker=MK[k],alpha=0.7,lw=0)
ax.axhline(1,color="k",ls=":",lw=0.8); ax.set_xticks(range(4),[PS[k] for k in NM]); ax.tick_params(axis="x",which="minor",bottom=False,top=False)
ax.set_ylabel("Path length / oracle"); ax.set_title("Path quality")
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
# 1. Anytime behaviour of RRT* and LS-RRT* on the 60 problems: best path length (divided by the oracle PRM's) recorded after every iteration, 1500 iterations.
# 2. (a) fraction of problems with a feasible path vs iteration; (b) median normalised cost over the problems already solved at that iteration, band = interquartile range.
H={k:np.array(v)/ORC[:,None] for k,v in pl["HIST"].items()}; it=np.arange(1,1501)
fig, axs = plt.subplots(1,2,figsize=(7.2,2.8))
import warnings; warnings.simplefilter("ignore",RuntimeWarning)
for k,v in H.items():
    axs[0].plot(it,np.isfinite(v).mean(0),color=COL[k],ls=LSt[k],label=PS[k])
    vv=np.where(np.isfinite(v),v,np.nan); med=np.nanmedian(vv,0); q1=np.nanpercentile(vv,25,0); q3=np.nanpercentile(vv,75,0)
    axs[1].fill_between(it,q1,q3,color=COL[k],alpha=0.18,lw=0); axs[1].plot(it,med,color=COL[k],ls=LSt[k],label=PS[k])
axs[0].set_xscale("log"); axs[0].set_xlabel("Iteration"); axs[0].set_ylabel("Fraction of problems solved"); axs[0].set_title("Learned sampling finds paths earlier")
axs[0].xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); axs[0].legend(loc="lower right"); axs[0].set_ylim(-0.02,1.04)
axs[1].set_xscale("log"); axs[1].set_xlabel("Iteration"); axs[1].set_ylabel("Path length / oracle"); axs[1].set_title("Learned sampling starts near the reference cost")
axs[1].xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); axs[1].axhline(1,color="k",ls=":",lw=0.8); axs[1].legend(loc="upper right"); axs[1].set_xlim(10,1500)
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout(); save_fig(fig,"Fig12_planning_convergence",7.2)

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
ax.set_xticks(ang,crit,fontsize=7); ax.set_ylim(0,1.05); ax.set_rlabel_position(180); ax.set_yticks([0.25,0.5,0.75,1.0],["0.25","0.5","0.75","1.0"],fontsize=6.5)
ax.tick_params(axis="x",pad=9); ax.grid(lw=0.4,color="0.8"); ax.spines["polar"].set_linewidth(0.8)
ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.1),ncol=2,fontsize=6.5)
fig.subplots_adjust(left=0.14,right=0.86,top=0.88,bottom=0.22); save_fig(fig,"Fig15_radar_summary",3.5)