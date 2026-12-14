"""Figure generation step 02 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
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
ax.xaxis.set_major_locator(FixedLocator(n)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v/1000:g}k")); ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_locator(FixedLocator([50,100,200,400])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(45,520); ax.set_xlim(1800,85000); ax.legend(loc="center right"); ax.set_title("Direct MLP error falls slowly with data"); panel_letter(ax,"a")
ax=axs[1]; ep=np.arange(1,len(d["loss"])+1)
ax.plot(ep,d["loss"],color="#0072B2",label="Training loss"); ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss (MSE/2)",color="#0072B2")
ax2=ax.twinx(); ax2.plot(ep,d["val"],color="#D55E00",ls="--",label="Validation R²"); ax2.set_ylabel("Validation R²",color="#D55E00")
ax2.tick_params(direction="in",which="both"); ax.set_title("Convergence of the n = 60k model")
ax.legend(handles=ax.get_lines()+ax2.get_lines(),loc="center right"); panel_letter(axs[1],"b")
fig.tight_layout(); save_fig(fig,"Fig02_ik_learning",7.2)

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
ax.legend(loc="upper left",bbox_to_anchor=(0.0,0.80),fontsize=7,handlelength=1.6)
ax=axs[1]; mm=[m for m in meths if m!="MLP only"]
bp=ax.boxplot([res[m]["it"] for m in mm],widths=0.55,showfliers=False,patch_artist=True,medianprops=dict(color="k"))
for p,m in zip(bp["boxes"],mm): p.set_facecolor(COL[m]); p.set_alpha(0.75)
ax.set_xticks([1,2,3],["DLS-home","DLS-restart","Hybrid"]); ax.set_ylabel("DLS iterations per pose"); ax.set_title("Iterations to converge")
ax.tick_params(axis="x",which="minor",bottom=False,top=False); panel_letter(ax,"b")
ax=axs[2]
for m in meths:
    x=np.sort(res[m]["ms"]); ax.step(x,np.arange(1,len(x)+1)/len(x),color=COL[m],ls=ls[m],where="post")
ax.set_xscale("log"); ax.set_xlabel("Solve time (ms)"); ax.set_ylabel("Cumulative fraction of poses"); ax.set_ylim(-0.02,1.04); ax.set_title("Computation time")
panel_letter(ax,"c")
fig.tight_layout(); save_fig(fig,"Fig03_ik_comparison",7.2)