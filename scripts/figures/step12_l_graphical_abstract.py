"""Figure generation step 12 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
# Methods: figures_v2/Graphical_Abstract.jpg
# 1. Summary graphic; every bar value is a result reported in the article (Tables 9, 11, 14, 15): IK success rate, median tracking RMSE,
# 2. median time to first planning path, and median final tuning objective. No new computation; bars drawn from those printed values.
fig=plt.figure(figsize=(8.0,3.6))
bg=fig.add_axes([0,0,1,1],zorder=0); bg.axis("off"); bg.set_xlim(0,1); bg.set_ylim(0,1)
bg.text(0.5,0.955,"Learning-augmented industrial robot control and motion planning (Python simulation study)",ha="center",fontsize=10.5,fontweight="bold")
heads=["Inverse kinematics\nMLP seed → DLS solver","Tracking control\nCTC + learned residual torque","Motion planning\nexperience-learned sampler","Gain tuning\nBayesian optimization"]
hc=["#DCE9F5","#FBE3D6","#E2F0D9","#EDE7F6"]
data=[(["DLS\nhome","DLS\nrestart","MLP+\nDLS"],[85.4,97.4,97.6],"Success (%)",(0,115),["#7F7F7F","#0072B2","#D55E00"],"97.6 % success,\n64 % fewer iterations"),
      (["PID","CTC","CTC+\nMLP","CTC+\nGP"],[36.4,54.4,4.91,5.45],"Median RMSE (mrad)",(0,65),["#7F7F7F","#0072B2","#E69F00","#D55E00"],"~90 % lower error\nat equal energy"),
      (["RRT*","LS-RRT*"],[15.1,10.8],"Median first path (ms)",(0,19),["#0072B2","#D55E00"],"Faster first path on\n42 of 59 problems"),
      (["Random","GA","BO"],[0.607,0.734,0.466],"Median final objective J",(0,0.9),["#7F7F7F","#009E73","#D55E00"],"Best in 10/10 seeds,\n64 % below manual tuning")]
for i,(h,c,(lab,v,yl,ylim,cols,msg)) in enumerate(zip(heads,hc,data)):
    x0=0.02+i*0.245
    bg.add_patch(FancyBboxPatch((x0,0.17),0.225,0.71,boxstyle="round,pad=0.005,rounding_size=0.015",fc="white",ec="#555555",lw=0.8))
    bg.add_patch(FancyBboxPatch((x0,0.76),0.225,0.12,boxstyle="round,pad=0.005,rounding_size=0.015",fc=c,ec="#555555",lw=0.8))
    bg.text(x0+0.1125,0.82,h,ha="center",va="center",fontsize=7.5,fontweight="bold")
    ax=fig.add_axes([x0+0.055,0.37,0.155,0.35],zorder=2)
    ax.bar(range(len(v)),v,color=cols,edgecolor="k",lw=0.5)
    for j,val in enumerate(v): ax.text(j,val+ylim[1]*0.02,f"{val:g}",ha="center",fontsize=6.5)
    ax.set_xticks(range(len(v)),lab,fontsize=6); ax.tick_params(axis="y",labelsize=6); ax.set_ylabel(yl,fontsize=6.5); ax.set_ylim(*ylim)
    ax.tick_params(axis="x",which="both",bottom=False,top=False); ax.tick_params(axis="y",which="minor",left=False,right=False)
    bg.text(x0+0.1125,0.225,msg,ha="center",va="center",fontsize=7,color="#B04000",fontweight="bold")
    if i<3: bg.add_patch(FancyArrowPatch((x0+0.228,0.52),(x0+0.243,0.52),arrowstyle="-|>",mutation_scale=8,color="#555555"))
bg.add_patch(FancyBboxPatch((0.02,0.03),0.96,0.09,boxstyle="round,pad=0.005,rounding_size=0.015",fc="#F2F2F2",ec="#555555",lw=0.8))
bg.text(0.5,0.075,"Learning supplies initial guesses, corrections and search bias; classical solvers keep responsibility for accuracy, stability and feasibility.",ha="center",va="center",fontsize=7.8)
fig.savefig("figures_v2/Graphical_Abstract.jpg",dpi=600,pil_kwargs={"quality":95}); plt.close(fig); print("ok")