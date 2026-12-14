"""Experiment 3: six-gain PID tuning by random search, a real-coded genetic algorithm and GP-EI Bayesian optimization, 10 seeds x 40 evaluations (Section 4.6).
Runtime about 2 min. Output: bo.pkl."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from robotml.config import CACHE
import numpy as np, time, pickle
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel, ConstantKernel as C
from robotml.arm2link import *

from sklearn.gaussian_process.kernels import Matern
# ---------- Exp4: PID gain tuning — random search vs genetic algorithm vs Bayesian optimisation (GP-EI) ----------
blo = np.log10([50,50, 1,1, 2,2]); bhi = np.log10([2000,2000, 1000,1000, 200,200])
def eval_gains(Xlog):   # Xlog (N,6) in log10 space -> objective (N,)
    N=len(Xlog); G=10**Xlog
    P=plant_params(N, 1.5, 1.0)
    c=make_pid(Kp=G[:,0:2], Ki=G[:,2:4], Kd=G[:,4:6])
    with np.errstate(all="ignore"):
        r=simulate(c, N, P, T=4.0, speed=np.ones(N), phase=0.0, seed=5, log_every=10**6)
    J = r["rmse"]/REF[0] + 0.3*r["energy"]/REF[1]
    J[~np.isfinite(J)] = 10.0
    return np.minimum(J, 10.0), r["rmse"], r["energy"]
REF=(1.0,1.0); _, r0, e0 = eval_gains(np.log10([[400,250,200,120,40,25]])); REF=(r0[0], e0[0])
J0 = eval_gains(np.log10([[400,250,200,120,40,25]]))[0][0]; print("hand-tuned baseline J", J0, "rmse", r0, "energy", e0)
NS, NE = 10, 40
def lhs(n, rng):
    u=(np.argsort(rng.random((6,n)),axis=1).T + rng.random((n,6)))/n
    return blo + u*(bhi-blo)
# Random search
rr=np.random.default_rng(1); Xr=np.stack([blo+(bhi-blo)*rr.random((NE,6)) for _ in range(NS)])
Jr,_,_=eval_gains(Xr.reshape(-1,6)); Jr=Jr.reshape(NS,NE)
# GA: pop 8, 5 generations, tournament + blend crossover + gaussian mutation, elitism 2
rg=np.random.default_rng(2); pop=np.stack([lhs(8,rg) for _ in range(NS)]); Jg_hist=[]
fit=eval_gains(pop.reshape(-1,6))[0].reshape(NS,8); Jg_hist.append(fit.copy())
for gen in range(4):
    new=np.zeros_like(pop)
    for s in range(NS):
        o=np.argsort(fit[s]); new[s,:2]=pop[s,o[:2]]
        for k in range(2,8):
            a,b=[min(rg.choice(8,2,replace=False),key=lambda i:fit[s,i]) for _ in range(2)]
            al=rg.uniform(-0.25,1.25,6); ch=pop[s,a]+al*(pop[s,b]-pop[s,a]) + 0.08*(bhi-blo)*rg.standard_normal(6)*(rg.random(6)<0.3)
            new[s,k]=np.clip(ch,blo,bhi)
    pop=new; fit=eval_gains(pop.reshape(-1,6))[0].reshape(NS,8); Jg_hist.append(fit.copy())
Jg=np.concatenate(Jg_hist,axis=1)   # evaluation order (elites re-evaluated count as evaluations)
# BO: 8 LHS + 32 EI
from scipy.stats import norm
rb=np.random.default_rng(3); Xb=np.stack([lhs(8,rb) for _ in range(NS)]); Jb=eval_gains(Xb.reshape(-1,6))[0].reshape(NS,8)
Xb=list(Xb); Jb=list(Jb)
for it in range(NE-8):
    newX=[]
    for s in range(NS):
        X=(np.array(Xb[s])-blo)/(bhi-blo); y=np.log(np.array(Jb[s]))
        gp=GaussianProcessRegressor(C(1.0)*Matern(length_scale=np.ones(6)*0.3,nu=2.5,length_scale_bounds=(1e-2,10))+WhiteKernel(1e-4,(1e-6,1e-1)),
                                    normalize_y=True, random_state=0).fit(X,y)
        cand=rb.random((3000,6)); best=X[np.argmin(y)]
        cand[:1000]=np.clip(best+0.08*rb.standard_normal((1000,6)),0,1)
        mu,sd=gp.predict(cand,return_std=True); imp=y.min()-mu-0.01; z=imp/np.maximum(sd,1e-9)
        ei=imp*norm.cdf(z)+sd*norm.pdf(z); newX.append(blo+cand[np.argmax(ei)]*(bhi-blo))
    jn=eval_gains(np.array(newX))[0]
    for s in range(NS): Xb[s]=np.vstack([Xb[s],newX[s]]); Jb[s]=np.append(Jb[s],jn[s])
    if it%8==7: print("BO iter", it+9)
Jb=np.array(Jb)
best_traces={k: np.minimum.accumulate(v,axis=1) for k,v in {"Random search":Jr,"Genetic algorithm":Jg,"Bayesian optimisation (GP-EI)":Jb}.items()}
for k,v in best_traces.items(): print(k, "final best J median %.4f IQR %.4f-%.4f"%(np.median(v[:,-1]),*np.percentile(v[:,-1],[25,75])))
# best BO gains overall and validation across 30 MC conditions vs hand-tuned PID
sb=np.argmin(Jb.min(1)); xbest=np.array(Xb[sb])[np.argmin(Jb[sb])]; gbest=10**xbest; print("BO best gains", np.round(gbest,1))
pickle.dump(dict(best_traces=best_traces, J0=J0, gbest=gbest, raw=dict(Jr=Jr,Jg=Jg,Jb=Jb)), open(CACHE+"bo.pkl","wb"))
print("saved bo.pkl")
