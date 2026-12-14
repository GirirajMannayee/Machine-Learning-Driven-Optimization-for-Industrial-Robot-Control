"""Figure generation step 03 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
mc=pickle.load(open(CACHE+"mc.pkl","rb")); MC=mc["MC"]; ctr=list(MC.keys()); k=int(np.argsort(mc["mp"])[len(mc["mp"])//2])
LS={"PID":":","CTC":"--","CTC + MLP residual":"-","CTC + GP residual":"-."}; short={"PID":"PID","CTC":"CTC","CTC + MLP residual":"CTC+MLP","CTC + GP residual":"CTC+GP"}
def logfmt(ax,ticks):
    ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
# Methods: Fig04_tracking_timeseries.jpg
# 1. One Monte Carlo trial (median payload of the 30) of the simulated 2-link arm tracking a two-tone joint reference for 10 s at 1 kHz.
# 2. Controllers: PID, computed-torque control (CTC, wn = 30 rad/s) on a nominal model, and CTC plus a learned residual torque (MLP or GP).
# 3. (a) joint-2 reference and response for CTC and CTC + MLP residual; (b) Euclidean joint error norm, log scale, logged every 10 ms;
# 4. (c) joint-1 torque command for CTC and CTC + GP residual. The first 1 s (start-up transient) is shaded and excluded from all metrics.
fig, axs = plt.subplots(3,1,figsize=(7.2,5.8),sharex=True); t=MC["CTC"]["t"]
ax=axs[0]; ax.plot(t,MC["CTC"]["qr"][:,k,1],color="k",lw=1.0,label="Reference")
for c in ["CTC","CTC + MLP residual"]: ax.plot(t,MC[c]["q"][:,k,1],color=COL[c],ls=LS[c],lw=1.2,label=c)
ax.set_ylabel("Joint 2 angle (rad)"); ax.set_ylim(0.4,2.45); ax.legend(loc="upper center",ncol=3,fontsize=7,bbox_to_anchor=(0.5,1.0))
ax.set_title("Learned residual removes the payload-induced offset"); panel_letter(ax,"a",dx=-0.08)
ax=axs[1]
for c in ctr: ax.plot(t,np.maximum(np.linalg.norm(MC[c]["e"][:,k,:],axis=1),1e-5)*1e3,color=COL[c],ls=LS[c],lw=1.0,label=c)
ax.set_yscale("log"); ax.set_ylabel("Error norm ‖e‖ (mrad)"); ax.set_ylim(0.03,3000); logfmt(ax,[0.1,1,10,100,1000]); ax.legend(loc="upper center",ncol=4,fontsize=7)
ax.set_title("Tracking error over the trial"); panel_letter(ax,"b",dx=-0.08)
ax=axs[2]
for c in ["CTC","CTC + GP residual"]: ax.plot(t,MC[c]["tau"][:,k,0],color=COL[c],ls=LS[c],lw=1.0,label=c)
ax.set_ylabel("Joint 1 torque (N·m)"); ax.set_xlabel("Time (s)"); ax.set_ylim(-12,56); ax.legend(loc="upper center",ncol=2,fontsize=7)
ax.set_title("Torque commands differ only slightly"); panel_letter(ax,"c",dx=-0.08)
for a in axs: a.axvspan(0,1,color="0.88",lw=0,zorder=0)
axs[2].set_xlim(0,10); fig.tight_layout(); save_fig(fig,"Fig04_tracking_timeseries",7.2)

# Methods: Fig06_montecarlo_distributions.jpg
# 1. 30 paired Monte Carlo trials: payload U(1,2) kg, friction scale U(0.8,1.2), speed scale U(0.8,1.2), random phase; same conditions for every controller.
# 2. (a) joint-space RMSE and (b) peak error per trial, both after the 1 s transient; points = trials, box = median and IQR, whiskers 1.5 IQR; log scale.
# 3. Grey lines join the same trial across controllers (paired design).
fig, axs = plt.subplots(1,2,figsize=(7.2,3.0)); rng=np.random.default_rng(1)
for ax,key,lab,ttl,tk in [(axs[0],"rmse","RMSE (mrad)","Learned residuals cut RMSE about tenfold",[2,5,10,20,50]),(axs[1],"emax","Peak error (mrad)","Peak errors follow the same order",[10,20,50,100,200])]:
    Y=[MC[c][key]*1e3 for c in ctr]
    for j in range(len(Y[0])): ax.plot(range(4),[y[j] for y in Y],color="0.82",lw=0.4,zorder=0)
    bp=ax.boxplot(Y,positions=range(4),widths=0.5,showfliers=False,patch_artist=True,medianprops=dict(color="k",lw=1.3),zorder=1)
    for p,c in zip(bp["boxes"],ctr): p.set_facecolor("none"); p.set_edgecolor(COL[c]); p.set_linewidth(1.2)
    for i,c in enumerate(ctr): ax.scatter(i+rng.uniform(-0.13,0.13,len(Y[i])),Y[i],s=9,color=COL[c],marker=MK[c],alpha=0.85,lw=0,zorder=2)
    ax.set_yscale("log"); logfmt(ax,tk); ax.set_xticks(range(4),[short[c] for c in ctr]); ax.tick_params(axis="x",which="minor",bottom=False,top=False)
    ax.set_ylabel(lab); ax.set_title(ttl); ax.margins(y=0.08)
panel_letter(axs[0],"a"); panel_letter(axs[1],"b"); fig.tight_layout(); save_fig(fig,"Fig06_montecarlo_distributions",7.2)

# Methods: Fig08_accuracy_energy.jpg
# 1. Each point is one of the 30 paired Monte Carlo trials: x = mechanical energy, integral of |tau . qdot| after the 1 s transient; y = joint RMSE (log).
# 2. Large crosses mark each controller's median; the scatter shows whether accuracy gains cost extra energy.
fig, ax = plt.subplots(figsize=(3.5,3.0))
for c in ctr:
    ax.scatter(MC[c]["energy"],MC[c]["rmse"]*1e3,s=12,color=COL[c],marker=MK[c],alpha=0.7,lw=0,label=short[c])
    ax.scatter(np.median(MC[c]["energy"]),np.median(MC[c]["rmse"])*1e3,s=60,color=COL[c],marker="X",edgecolor="k",lw=0.6,zorder=3)
ax.set_yscale("log"); logfmt(ax,[3,5,10,20,50]); ax.set_xlabel("Mechanical energy (J)"); ax.set_ylabel("RMSE (mrad)"); ax.set_title("Accuracy gained at equal energy")
ax.legend(loc="center",fontsize=7,ncol=2,bbox_to_anchor=(0.5,0.53),columnspacing=0.8,handletextpad=0.3); ax.margins(0.06)
fig.tight_layout(); save_fig(fig,"Fig08_accuracy_energy",3.5)

# ---------- residual parity ----------
rs=pickle.load(open(CACHE+"resid.pkl","rb")); Rh=rs["Rh"]; ra=rs["resid_acc"]
# Methods: Fig05_residual_parity.jpg
# 1. Residual torque = applied torque minus the nominal-model torque at the measured acceleration, from 24 000 excitation samples (1.5 kg payload).
# 2. 2000 samples were held out; MLP (trained on 22 000) and GP (trained on 800) predictions are plotted against the held-out values per joint.
# 3. GP panels show every 10th held-out point with its 95 % predictive interval (±1.96 sd) as a vertical bar; dashed line = perfect prediction.
fig, axs = plt.subplots(2,2,figsize=(7.2,5.6))
for j in range(2):
    lim=np.array([Rh[:,j].min(),Rh[:,j].max()]); lim=lim+np.array([-1,1])*0.06*np.ptp(lim)
    ax=axs[j,0]; ax.scatter(Rh[:,j],rs["ml_mu"][:,j],s=4,color=COL["CTC + MLP residual"],alpha=0.4,lw=0)
    ax.plot(lim,lim,"k--",lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.text(0.04,0.95,f"R² = {ra['mlp_r2'][j]:.4f}\nRMSE = {ra['mlp_rmse'][j]:.3f} N·m",transform=ax.transAxes,va="top",fontsize=7)
    ax.set_title(f"MLP, joint {j+1}"); ax.set_xlabel("Measured residual torque (N·m)"); ax.set_ylabel("Predicted (N·m)")
    ax=axs[j,1]; s=slice(None,None,10)
    ax.errorbar(Rh[s,j],rs["gp_mu"][s,j],yerr=1.96*rs["gp_sd"][s,j],fmt="o",ms=2,color=COL["CTC + GP residual"],ecolor=COL["CTC + GP residual"],elinewidth=0.5,alpha=0.6,capsize=0)
    ax.plot(lim,lim,"k--",lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.text(0.04,0.95,f"R² = {ra['gp_r2'][j]:.4f}\nRMSE = {ra['gp_rmse'][j]:.3f} N·m\n95 % coverage = {100*ra['cover95'][j]:.1f} %",transform=ax.transAxes,va="top",fontsize=7)
    ax.set_title(f"GP with 95 % interval, joint {j+1}"); ax.set_xlabel("Measured residual torque (N·m)"); ax.set_ylabel("Predicted (N·m)")
for a,l in zip(axs.ravel(),"abcd"): panel_letter(a,l)
fig.tight_layout(); save_fig(fig,"Fig05_residual_parity",7.2)

# ---------- robustness heatmap ----------
g=pickle.load(open(CACHE+"grid.pkl","rb")); G=g["GRID"]; pg=g["pg"]; sg=g["sg"]
# Methods: Fig07_robustness_heatmap.jpg
# 1. Deterministic sweep: tip payload 0–3 kg (step 0.5) x trajectory speed scale 0.5–1.5 (step 0.25), nominal friction, 8 s per run, metrics after 1 s.
# 2. Cell values: joint RMSE in mrad for CTC (a) and CTC + MLP residual (b); log colour scale shared by (a) and (b).
# 3. (c) ratio of CTC + MLP to CTC RMSE (diverging map centred on 1 = no change). The residual model was trained only at 1.5 kg (outlined row).
import matplotlib.colors as mcolors
fig, axs = plt.subplots(1,3,figsize=(7.2,3.1),gridspec_kw=dict(wspace=0.55))
norm=mcolors.LogNorm(vmin=1,vmax=200)
for ax,c,ttl in [(axs[0],"CTC","CTC"),(axs[1],"CTC + MLP residual","CTC + MLP residual")]:
    Z=G[c]["rmse"]*1e3; im=ax.imshow(Z,origin="lower",cmap="viridis",norm=norm,aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j,i,f"{Z[i,j]:.0f}" if Z[i,j]>=10 else f"{Z[i,j]:.1f}",ha="center",va="center",fontsize=6.5,color="white" if Z[i,j]<40 else "black")
    ax.set_title(ttl)
cb=fig.colorbar(im,ax=axs[:2],fraction=0.03,pad=0.02); cb.set_label("RMSE (mrad)")
ratio=G["CTC + MLP residual"]["rmse"]/G["CTC"]["rmse"]
im2=axs[2].imshow(ratio,origin="lower",cmap="RdBu_r",norm=mcolors.TwoSlopeNorm(vcenter=1.0,vmin=0.0,vmax=2.0),aspect="auto")
for i in range(ratio.shape[0]):
    for j in range(ratio.shape[1]): axs[2].text(j,i,f"{ratio[i,j]:.2f}",ha="center",va="center",fontsize=6.5)
axs[2].set_title("RMSE ratio (b)/(a)"); cb2=fig.colorbar(im2,ax=axs[2],fraction=0.08,pad=0.04); cb2.set_label("Ratio (1 = no change)"); cb2.set_ticks([0,0.5,1,1.5,2])
for ax in axs:
    ax.set_xticks(range(len(sg)),[f"{s:g}" for s in sg]); ax.set_yticks(range(len(pg)),[f"{p:g}" for p in pg])
    ax.minorticks_off(); ax.tick_params(top=False,right=False,direction="out"); ax.set_xlabel("Speed scale"); ax.set_ylabel("Payload (kg)")
    ax.add_patch(matplotlib.patches.Rectangle((-0.5,2.5),len(sg),1,fill=False,ec="k",lw=1.2))
for a,l in zip(axs,"abc"): panel_letter(a,l,dx=-0.3)
save_fig(fig,"Fig07_robustness_heatmap",7.2)