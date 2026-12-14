"""Experiment 4: experience-learned sampling for RRT* in a structured work cell; RRT, PRM, RRT*, LS-RRT* on 60 oracle-feasible problems (Section 4.5).
Runtime about 10 min. Output: plan.pkl."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from robotml.config import CACHE
import numpy as np, time, pickle
from robotml.planning import *
from robotml import planning as _pl

# task zones (recurring pick and place stations), chosen once from free configurations of the fixed cell
rz = np.random.default_rng(31); fixed_obs=np.array(FIXED)
def free_pt(rng):
    while True:
        q=rng.uniform(LO,HI,2)
        if not in_collision(q,fixed_obs)[0] and np.all(np.abs(q)<2.8): return q
PICK=[free_pt(rz) for _ in range(3)]; PLACE=[]
while len(PLACE)<3:
    q=free_pt(rz)
    if min(np.linalg.norm(q-p) for p in PICK)>2.5: PLACE.append(q)
def sample_problem(rng, obs):
    for _ in range(200):
        s=PICK[rng.integers(3)]+0.15*rng.standard_normal(2); g=PLACE[rng.integers(3)]+0.15*rng.standard_normal(2)
        if not in_collision(np.vstack([s,g]),obs).any(): return s,g
    return None
def feat(s,g,obs):
    o=obs[3:]; o=o[np.argsort(np.arctan2(o[:,1],o[:,0]))]; return np.hstack([s,g,o.ravel()])

# experience library from oracle (dense PRM) solutions
rng=np.random.default_rng(2026); lib_F=[]; lib_P=[]; t0=time.time(); att=0
while len(lib_F)<150:
    att+=1; obs=make_env(rng); sg=sample_problem(rng,obs)
    if sg is None: continue
    s,g=sg; r=prm(s,g,obs,n=1200,k=12,rng=rng)
    if r["ok"]:
        P=r["path"]; lib_F.append(feat(s,g,obs))
        lib_P.append(np.vstack([P[j]+np.linspace(0,1,6)[:,None]*(P[j+1]-P[j]) for j in range(len(P)-1)]))
print("library 150 from", att, "attempts in %.0fs"%(time.time()-t0))
lib_F=np.array(lib_F); mu_f=lib_F.mean(0); sd_f=lib_F.std(0)+1e-9
def learned_sampler_factory(s,g,obs,K=5,bw=0.12):
    f=(feat(s,g,obs)-mu_f)/sd_f; nn=np.argsort(np.linalg.norm((lib_F-mu_f)/sd_f-f,axis=1))[:K]
    pts=np.vstack([lib_P[i] for i in nn])
    return lambda r: np.clip(pts[r.integers(len(pts))]+bw*r.standard_normal(2),LO,HI)

NT=60; NAMES=["RRT","PRM","RRT*","LS-RRT* (learned sampler)"]
R={k:[] for k in NAMES}; HIST={"RRT*":[], "LS-RRT* (learned sampler)":[]}; ORC=[]; EX=None
rt=np.random.default_rng(909); dropped=0
while len(ORC)<NT:
    obs=make_env(rt); sg=sample_problem(rt,obs)
    if sg is None: continue
    s,g=sg; orc=prm(s,g,obs,n=2000,k=15,rng=np.random.default_rng(int(rt.integers(1e9))))
    if not orc["ok"]: dropped+=1; continue
    ORC.append(orc["cost"]); seed=int(rt.integers(1e9))
    a=rrt_star(s,g,obs,n_iter=3000,star=False,rng=np.random.default_rng(seed))
    b=prm(s,g,obs,rng=np.random.default_rng(seed))
    c=rrt_star(s,g,obs,rng=np.random.default_rng(seed),trace=True)
    d=rrt_star(s,g,obs,sampler=learned_sampler_factory(s,g,obs),rng=np.random.default_rng(seed),trace=True)
    for k,x in zip(NAMES,[a,b,c,d]): R[k].append(x)
    HIST["RRT*"].append(c["hist"]); HIST["LS-RRT* (learned sampler)"].append(d["hist"])
    if EX is None and all(x["ok"] for x in [a,b,c,d]): EX=dict(obs=obs,s=s,g=g,paths={k:R[k][-1]["path"] for k in NAMES})
    if len(ORC)%15==0: print(len(ORC),"feasible problems done")
print("infeasible problems dropped by oracle:", dropped)
ORC=np.array(ORC)
for k,v in R.items():
    ok=np.array([x["ok"] for x in v]); cst=np.array([x["cost"] for x in v])/ORC
    print(f"{k}: success {100*ok.mean():.1f}%  median cost/oracle {np.nanmedian(cst):.3f}  median t_first {np.nanmedian([x['t_first'] for x in v])*1e3:.1f} ms  median checks {np.median([x['checks'] for x in v]):.0f}")
qq=np.linspace(LO,HI,241); QQ=np.array(np.meshgrid(qq,qq,indexing="ij")).reshape(2,-1).T
occ=in_collision(QQ,EX["obs"]).reshape(241,241)
for k in R:
    for x in R[k]: x.pop("hist",None)
pickle.dump(dict(R=R,HIST=HIST,EX=EX,occ=occ,qq=qq,ORC=ORC,dropped=dropped,PICK=np.array(PICK),PLACE=np.array(PLACE),lib_n=150,lib_att=att),
            open(CACHE+"plan.pkl","wb"))
print("saved plan.pkl")
