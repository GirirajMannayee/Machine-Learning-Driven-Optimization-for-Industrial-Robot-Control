"""Figure generation step 11 (run in order; later steps overwrite earlier drafts of the same figure, as in the original session)."""
import sys, pathlib, os; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from robotml.plotstyle import *
import json, re, collections
import json, collections
from matplotlib.patches import Arc
B=json.load(open(CACHE+"biblio.json")); grp=json.load(open(CACHE+"ref_groups.json"))
per=lambda y: "≤1999" if y<2000 else "2000–09" if y<2010 else "2010–14" if y<2015 else "2015–19" if y<2020 else "2020–24" if y<2025 else "2025–26"
P=["≤1999","2000–09","2010–14","2015–19","2020–24","2025–26"]
gs=["Inverse kinematics","Dynamics learning and control","Friction, identification, calibration","Motion planning","Controller tuning and optimization","Robot learning, deployment, safety","Statistics and software"][::-1]
C=collections.Counter(per(B[d]["year"]) for d in B)
# Methods: figures_v2/Fig00_literature_landscape.jpg
# 1. Input: the 180 references of the article with year and DOI from their Crossref records; each assigned by the authors to one thematic group of Section 2.
# 2. (a) count per publication period; (b) count per thematic group, stacked by period (same colours as a). Counts are exact (no estimation).
cols=plt.cm.viridis(np.linspace(0.1,0.9,len(P)))
fig=plt.figure(figsize=(7.2,3.4)); gsp=fig.add_gridspec(1,2,width_ratios=[1,1.55],left=0.08,right=0.97,bottom=0.27,top=0.9,wspace=0.95)
ax=fig.add_subplot(gsp[0]); v=[C[p] for p in P]
ax.bar(range(len(P)),v,color=cols,edgecolor="k",lw=0.5)
for i,x in enumerate(v): ax.text(i,x+1.5,str(x),ha="center",fontsize=7)
ax.set_xticks(range(len(P)),P,rotation=40,ha="right"); ax.tick_params(axis="x",which="minor",bottom=False,top=False)
ax.set_ylabel("Cited articles"); ax.set_ylim(0,max(v)*1.15); ax.set_title(f"By period (n = {len(B)})"); panel_letter(ax,"a",dx=-0.3)
ax=fig.add_subplot(gsp[1]); left=np.zeros(len(gs))
for p,c in zip(P,cols):
    w=np.array([sum(1 for d in B if grp[d]==g and per(B[d]["year"])==p) for g in gs]); ax.barh(range(len(gs)),w,left=left,color=c,edgecolor="k",lw=0.4,label=p); left+=w
for i,t in enumerate(left): ax.text(t+0.8,i,str(int(t)),va="center",fontsize=7)
ax.set_yticks(range(len(gs)),gs); ax.tick_params(axis="y",which="minor",left=False,right=False); ax.set_xlabel("Cited articles"); ax.set_xlim(0,max(left)*1.15)
ax.set_title("By thematic group"); panel_letter(ax,"b",dx=-0.75)
fig.legend(*ax.get_legend_handles_labels(),loc="lower center",ncol=6,fontsize=7,title="Publication period",title_fontsize=7,bbox_to_anchor=(0.55,0.0))
save_fig(fig,"../figures_v2/Fig00_literature_landscape",7.2)

# Methods: figures_v2/Fig02_robot_configurations.jpg
# 1. (a) UR5 chain computed by forward kinematics from the standard DH parameters of Table 6 at one configuration inside the sampled ranges.
# 2.     Frame origins are joined by straight segments; green arrows show each joint's rotation axis (z of frame i-1). Not a CAD rendering.
# 3. (b) two-link vertical-plane arm with the link lengths and masses of Table 7, drawn at q1 = 35 deg, q2 = 50 deg, tip payload marked.
d=[0.089159,0,0,0.10915,0.09465,0.0823]; a=[0,-0.425,-0.39225,0,0,0]; al=[np.pi/2,0,0,np.pi/2,-np.pi/2,0]
q=np.array([0.4,-1.9,1.3,-1.0,1.57,0.0]); T=np.eye(4); Ts=[T.copy()]
for i in range(6):
    ct,st=np.cos(q[i]),np.sin(q[i]); ca,sa=np.cos(al[i]),np.sin(al[i])
    A=np.array([[ct,-st*ca,st*sa,a[i]*ct],[st,ct*ca,-ct*sa,a[i]*st],[0,sa,ca,d[i]],[0,0,0,1.]]); T=T@A; Ts.append(T.copy())
P3=np.array([t[:3,3] for t in Ts])
fig=plt.figure(figsize=(7.2,3.6)); ax=fig.add_subplot(1,2,1,projection="3d")
ax.xaxis.pane.fill=ax.yaxis.pane.fill=ax.zaxis.pane.fill=False; ax.grid(False)
ax.plot(P3[:,0],P3[:,1],P3[:,2],"-",color="#0072B2",lw=3.2,solid_capstyle="round")
ax.scatter(P3[:-1,0],P3[:-1,1],P3[:-1,2],s=30,color="#D55E00",depthshade=False); ax.scatter(*P3[-1],s=45,marker="s",color="k",depthshade=False)
for i in range(6):
    z=Ts[i][:3,2]*0.1; o=Ts[i][:3,3]; ax.quiver(*o,*z,color="#009E73",lw=1.3,arrow_length_ratio=0.35)
for i,off in [(0,(0.05,0.03,0.0)),(1,(0.05,0.02,0.04)),(2,(0.04,0.03,0.03))]:
    ax.text(*(Ts[i][:3,3]+np.array(off)),f"q{i+1}",fontsize=7)
w0=P3[4]; ax.text(w0[0]+0.02,w0[1]+0.05,w0[2]+0.17,"wrist q4–q6",fontsize=7)
ax.plot([w0[0],w0[0]+0.02],[w0[1],w0[1]+0.05],[w0[2]+0.02,w0[2]+0.15],color="0.3",lw=0.6)
fl=P3[-1]; ax.text(fl[0]-0.05,fl[1]-0.2,fl[2]-0.17,"tool flange",fontsize=7)
ax.plot([fl[0],fl[0]-0.03],[fl[1],fl[1]-0.15],[fl[2]-0.02,fl[2]-0.14],color="0.3",lw=0.6)
ax.plot([-0.12,0.12],[0,0],[0,0],color="0.45",lw=5); ax.text(-0.05,-0.15,-0.04,"base",fontsize=7)
ax.set_xlabel("x (m)",labelpad=-6,fontsize=7); ax.set_ylabel("y (m)",labelpad=-6,fontsize=7); ax.set_zlabel("z (m)",labelpad=-8,fontsize=7)
ax.tick_params(labelsize=6,pad=-2); ax.set_box_aspect((1,1,0.9)); ax.view_init(20,-60)
lim=lambda c: (c.min()-0.15,c.max()+0.15); ax.set_xlim(*lim(P3[:,0])); ax.set_ylim(*lim(P3[:,1])); ax.set_zlim(-0.05,max(P3[:,2])+0.15)
ax.set_title("UR5, six revolute joints (IK study)",fontsize=8,pad=2); ax.text2D(-0.02,1.0,"a",transform=ax.transAxes,fontweight="bold",fontsize=10)
ax2=fig.add_subplot(1,2,2); l1,l2=0.45,0.35; q1,q2=np.radians(35),np.radians(50)
e=np.array([l1*np.cos(q1),l1*np.sin(q1)]); w=e+l2*np.array([np.cos(q1+q2),np.sin(q1+q2)])
ax2.plot([0,e[0]],[0,e[1]],color="#0072B2",lw=5,solid_capstyle="round"); ax2.plot([e[0],w[0]],[e[1],w[1]],color="#56B4E9",lw=5,solid_capstyle="round")
ax2.plot(0,0,"o",ms=9,color="#D55E00"); ax2.plot(*e,"o",ms=8,color="#D55E00"); ax2.plot(*w,"s",ms=9,color="k")
ax2.fill([-0.1,0.1,0.1,-0.1],[-0.06,-0.06,-0.02,-0.02],color="0.6",lw=0)
ax2.plot([0,0.3],[0,0],"k--",lw=0.7); ax2.add_patch(Arc((0,0),0.3,0.3,theta1=0,theta2=35,lw=0.9)); ax2.text(0.17,0.035,"q₁",fontsize=8)
ext=e+0.22*np.array([np.cos(q1),np.sin(q1)]); ax2.plot([e[0],ext[0]],[e[1],ext[1]],"k--",lw=0.7)
ax2.add_patch(Arc(e,0.22,0.22,theta1=35,theta2=85,lw=0.9)); ax2.text(e[0]+0.075,e[1]+0.085,"q₂",fontsize=8)
ax2.text(e[0]/2+0.05,e[1]/2-0.07,"l₁ = 0.45 m, m₁ = 4.5 kg",fontsize=7)
mid=(e+w)/2; ax2.text(mid[0]-0.33,mid[1]+0.02,"l₂ = 0.35 m\nm₂ = 2.8 kg",fontsize=7)
ax2.text(w[0]+0.05,w[1],"tip payload (0–3 kg)\nend effector (x, y)",fontsize=7,va="center")
ax2.annotate("",xy=(-0.25,0.33),xytext=(-0.25,0.53),arrowprops=dict(arrowstyle="-|>",lw=1)); ax2.text(-0.22,0.42,"g",fontsize=8,style="italic")
ax2.annotate("",xy=(0.14,-0.13),xytext=(-0.02,-0.13),arrowprops=dict(arrowstyle="-|>",lw=0.8)); ax2.text(0.15,-0.145,"x",fontsize=7)
ax2.annotate("",xy=(-0.02,0.03),xytext=(-0.02,-0.13),arrowprops=dict(arrowstyle="-|>",lw=0.8)); ax2.text(-0.06,0.035,"y",fontsize=7)
ax2.text(0.25,-0.22,"Joint torques τ₁, τ₂; viscous + Coulomb friction at each joint",fontsize=6.5,ha="center")
ax2.set_aspect("equal"); ax2.set_xlim(-0.35,0.9); ax2.set_ylim(-0.26,0.88); ax2.axis("off")
ax2.set_title("Two-link vertical-plane arm (control and planning)",fontsize=8); ax2.text(-0.02,1.0,"b",transform=ax2.transAxes,fontweight="bold",fontsize=10)
fig.subplots_adjust(left=0.01,right=0.99,wspace=0.08,top=0.9,bottom=0.03)
fig.savefig("figures_v2/Fig02_robot_configurations.jpg",dpi=600,pil_kwargs={"quality":95}); plt.close(fig); print("ok")