"""Figure generation step 01 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections

from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
# Methods: Fig01_framework.jpg
# 1. Schematic only: no data. Boxes name the four learning modules and the controllers/planners they feed,
# 2. as implemented in this study's Python code (scikit-learn MLP/GP, NumPy simulator).
fig, ax = plt.subplots(figsize=(7.2, 4.0)); ax.set_xlim(0,100); ax.set_ylim(0,58); ax.axis("off")
def box(x,y,w,h,txt,fc,ec="#333333",fs=7.5,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.5",fc=fc,ec=ec,lw=0.9))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",linespacing=1.25)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=9,lw=0.9,color="#333333"))
cols=[2,27,52,77]; W=21
heads=["1  Data generation","2  Learning modules","3  Control and planning","4  Evaluation"]
hc=["#DCE9F5","#FBE3D6","#E2F0D9","#EDE7F6"]
for x,h,c in zip(cols,heads,hc): box(x,51,W,4.5,h,c,fs=8,bold=True)
rows_y=[39,28,17,6]
data=["UR5 forward kinematics\n60 000 random poses","Excitation runs, 2-link arm\n24 000 (q, q̇, q̈, τ) samples","Oracle PRM solutions\n150 work-cell problems","Closed-loop simulations\nRK4, 1 kHz"]
learn=["MLP inverse kinematics\n256-256-128, ReLU","GP / MLP residual dynamics\nARD-RBF kernel","Experience-learned sampler\nk-NN kernel density","Bayesian optimisation\nGP-Matérn 5/2, EI"]
ctl=["Hybrid IK\nMLP seed + DLS refinement","Computed-torque control\n+ learned residual torque","LS-RRT* motion planner\n50 % learned samples","Auto-tuned PID gains\n40 evaluations"]
ev=["500 test poses\nsuccess, error, time","30 paired Monte Carlo trials\n+ 35-point sensitivity grid","60 oracle-feasible problems\ncost / oracle, time","10 seeds per optimiser\nbest-so-far objective"]
for i,y in enumerate(rows_y):
    box(cols[0],y,W,8,data[i],"white"); box(cols[1],y,W,8,learn[i],"#FFF6F0",ec="#D55E00")
    box(cols[2],y,W,8,ctl[i],"white"); box(cols[3],y,W,8,ev[i],"white")
    for a in range(3): arr(cols[a]+W+0.8,y+4,cols[a+1]-0.8,y+4)
for x in cols: arr(x+W/2,50.4,x+W/2,48.1)
fig.subplots_adjust(0.01,0.01,0.99,0.99)
save_fig(fig,"Fig01_framework",7.2)

# ---------- IK figures ----------
d = pickle.load(open(CACHE+"ik_res.pkl","rb")); res=d["res"]; lc=d["ik_lc"]
# Methods: Fig02_ik_learning.jpg
# 1. MLPs (256-256-128, ReLU, Adam, early stopping) mapped UR5 end-effector pose (position + 6D rotation) to joint sin/cos.
# 2. Each model trained on the first n of 60 000 uniformly sampled joint configurations; tested on the same 500 held-out poses.
# 3. (a) median and 90th-percentile position error of the MLP's direct joint prediction vs n (log axes).
# 4. (b) training loss and validation R^2 per epoch for the n = 60 000 model.
fig, axs = plt.subplots(1,2,figsize=(7.2,2.7))
n=[r["n"] for r in lc]; ax=axs[0]
ax.plot(n,[r["median_pos_mm"] for r in lc],"-o",color="#D55E00",ms=4,label="Median")
ax.plot(n,[r["p90_pos_mm"] for r in lc],"--s",color="#0072B2",ms=4,label="90th percentile")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Training poses, n"); ax.set_ylabel("MLP position error (mm)")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_: f"{v/1000:g}k"))
ax.set_ylim(50,500); ax.legend(loc="upper right"); ax.set_title("Direct MLP error falls slowly with data")
ax.margins(x=0.08); panel_letter(axs[0],"a")
ax=axs[1]; ep=np.arange(1,len(d["loss"])+1)
ax.plot(ep,d["loss"],color="#0072B2",label="Training loss"); ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss (MSE/2)",color="#0072B2")
ax2=ax.twinx(); ax2.plot(ep,d["val"],color="#D55E00",ls="--",label="Validation R²"); ax2.set_ylabel("Validation R²",color="#D55E00")
ax2.tick_params(direction="in"); ax.set_title("Convergence of the n = 60k model")
ax.legend(handles=ax.get_lines()+ax2.get_lines(),loc="center right"); panel_letter(axs[1],"b")
fig.tight_layout(); save_fig(fig,"Fig02_ik_learning",7.2)

# Methods: Fig03_ik_comparison.jpg
# 1. 500 held-out UR5 poses solved by four IK methods; DLS: damping 0.05, tolerance 0.1 mm / 1e-3 rad, 150 iterations max.
# 2. (a) empirical CDF of final position error (log x); dashed line marks the 0.1 mm success tolerance.
# 3. (b) DLS iterations per pose as box plots (whiskers 1.5 IQR, outliers hidden), MLP-only omitted (no iterations).
# 4. (c) empirical CDF of wall-clock solve time per pose (single thread, Python), MLP time included in the hybrid.
fig, axs = plt.subplots(1,3,figsize=(7.2,2.6))
meths=list(res.keys()); short={"DLS (home seed)":"DLS-home","DLS (5 random restarts)":"DLS-restart","MLP only":"MLP","MLP + DLS (hybrid)":"Hybrid"}
ax=axs[0]
for m in meths:
    x=np.sort(np.maximum(np.array(res[m]["pos"])*1e3,1e-4)); ax.step(x,np.arange(1,len(x)+1)/len(x),color=COL[m],where="post",label=short[m])
ax.axvline(0.1,color="k",ls=":",lw=0.8); ax.set_xscale("log"); ax.set_xlabel("Position error (mm)"); ax.set_ylabel("Cumulative fraction of poses")
ax.set_xlim(1e-4,1e3); ax.set_ylim(0,1.02); ax.set_title("Error distribution"); ax.legend(loc="center right",fontsize=7); panel_letter(ax,"a")
ax=axs[1]; mm=[m for m in meths if m!="MLP only"]
bp=ax.boxplot([res[m]["it"] for m in mm],widths=0.55,showfliers=False,patch_artist=True,medianprops=dict(color="k"))
for p,m in zip(bp["boxes"],mm): p.set_facecolor(COL[m]); p.set_alpha(0.75)
ax.set_xticks([1,2,3],[short[m] for m in mm]); ax.set_ylabel("DLS iterations per pose"); ax.set_title("Iterations to converge")
ax.tick_params(axis="x",which="minor",bottom=False,top=False); panel_letter(ax,"b")
ax=axs[2]
for m in meths:
    x=np.sort(res[m]["ms"]); ax.step(x,np.arange(1,len(x)+1)/len(x),color=COL[m],where="post",label=short[m])
ax.set_xscale("log"); ax.set_xlabel("Solve time (ms)"); ax.set_ylabel("Cumulative fraction of poses"); ax.set_ylim(0,1.02); ax.set_title("Computation time")
panel_letter(ax,"c")
fig.tight_layout(); save_fig(fig,"Fig03_ik_comparison",7.2)