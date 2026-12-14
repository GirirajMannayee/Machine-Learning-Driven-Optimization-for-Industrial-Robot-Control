"""Figure generation step 08 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
import matplotlib.colors as mcolors
pl=pickle.load(open(CACHE+"plan.pkl","rb")); R=pl["R"]; EX=pl["EX"]; NM=list(R.keys())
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
ax.text(0.97,0.97,"dark grey: fixed cell objects\nlight grey: random objects",transform=ax.transAxes,fontsize=6.5,va="top",ha="right")
ax=axs[1]; qq=pl["qq"]
ax.imshow(pl["occ"].T,origin="lower",extent=[qq[0],qq[-1],qq[0],qq[-1]],cmap=mcolors.ListedColormap(["white","0.75"]),aspect="auto")
for k in NM: p=EX["paths"][k]; ax.plot(p[:,0],p[:,1],color=COL[k],ls=LSt[k],lw=1.5,label=PS[k])
ax.plot(*EX["s"],"o",color="k",ms=5); ax.plot(*EX["g"],"*",color="k",ms=9)
ax.text(EX["s"][0]+0.12,EX["s"][1],"start",fontsize=7,va="center"); ax.text(EX["g"][0]+0.15,EX["g"][1],"goal",fontsize=7,va="center")
ax.set_xlabel("Joint 1, q₁ (rad)"); ax.set_ylabel("Joint 2, q₂ (rad)"); ax.set_title("Configuration space and planned paths")
ax.legend(loc="lower left",fontsize=7,framealpha=1,frameon=True,edgecolor="none")
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout(); save_fig(fig,"Fig10_planning_scene",7.2)