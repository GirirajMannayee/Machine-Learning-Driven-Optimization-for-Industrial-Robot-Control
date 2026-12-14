"""Experiment 2: excitation data, GP and MLP residual-torque models, 30-trial paired Monte Carlo and payload-speed grid (Sections 4.2-4.4).
Computed-torque gains Kp = 900, Kv = 60 (natural frequency 30 rad/s). Runtime about 4-6 min. Outputs: resid.pkl, mc.pkl, grid.pkl."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from robotml.config import CACHE
import numpy as np, time, pickle
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from robotml.arm2link import *

def make_gp_pred(gps, sx):
    parts=[]
    for gp in gps:
        k1 = gp.kernel_.k1; amp = k1.k1.constant_value; ls = k1.k2.length_scale
        Xt = gp.X_train_/ls; parts.append((amp, ls, Xt, gp.alpha_.ravel(), gp._y_train_std, gp._y_train_mean))
    def f(q, qd, v):
        Z = sx.transform(np.hstack([q,qd,v])); out=[]
        for amp, ls, Xt, al, ys, ym in parts:
            Zs = Z/ls; d2 = (Zs**2).sum(1)[:,None] + (Xt**2).sum(1)[None,:] - 2*Zs@Xt.T
            out.append((amp*np.exp(-0.5*d2))@al*ys + ym)
        return np.stack(out,-1)
    return f
def r2(y,p): return 1-((y-p)**2).sum(0)/((y-y.mean(0))**2).sum(0)

# ---- Monte Carlo conditions (seed 101) and sensitivity grid ----
NMC = 30
rmc = np.random.default_rng(101)
mp_mc = rmc.uniform(1.0, 2.0, NMC); fs_mc = rmc.uniform(0.8, 1.2, NMC)
sp_mc = rmc.uniform(0.8, 1.2, NMC); ph_mc = rmc.uniform(0, 2*np.pi, NMC)
Pmc = plant_params(NMC, mp_mc, fs_mc); Pn_mc = nominal_params(NMC)
pg = np.arange(0, 3.01, 0.5); sg = np.array([0.5,0.75,1.0,1.25,1.5])
PP, SS = np.meshgrid(pg, sg, indexing="ij"); Ng = PP.size
Pg = plant_params(Ng, PP.ravel(), 1.0); Png = nominal_params(Ng)

KP_CTC, KV_CTC = 900., 60.
# ---- excitation data with the deployed CTC gains ----
Nx = 6; Px = plant_params(Nx, mp=1.5, fric_scale=1.0); Pn_x = nominal_params(Nx)
buf = []; rng_acc = np.random.default_rng(3); base_ctc = make_ctc(Pn_x, Kp=KP_CTC, Kv=KV_CTC)
def collector(q, qd, qr, dqr, ddqr, st, dt):
    tau = np.clip(base_ctc(q, qd, qr, dqr, ddqr, st, dt), -np.array([120.,60.]), np.array([120.,60.]))
    qdd = fwd(q, qd, tau, Px) + 0.05*rng_acc.standard_normal((Nx,2))
    Mn, hn = dyn(q, qd, Pn_x); r = tau - ((Mn @ qdd[...,None])[...,0] + hn)
    st.setdefault("k",0); st["k"]+=1
    if st["k"] % 5 == 0: buf.append(np.hstack([q, qd, qdd, r]))
    return tau
exc = simulate(collector, Nx, Px, T=20.0, speed=np.array([0.6,0.8,1.0,1.2,1.4,1.6]), phase=np.linspace(0.3,2.8,Nx), seed=21)
D = np.concatenate(buf); Xd, Rd = D[:,:6], D[:,6:]; print("excitation samples", D.shape, "excitation RMSE mrad", np.round(exc["rmse"]*1e3,2))
perm = np.random.default_rng(5).permutation(len(Xd)); te_idx = perm[:2000]; tr_idx = perm[2000:]
sxg = StandardScaler().fit(Xd[tr_idx]); gp_idx = tr_idx[:800]; gps=[]; t0=time.time()
for j in range(2):
    ker = C(1.0)*RBF(length_scale=np.ones(6), length_scale_bounds=(1e-2,1e3)) + WhiteKernel(1e-2,(1e-5,1e1))
    gps.append(GaussianProcessRegressor(ker, normalize_y=True, n_restarts_optimizer=1, random_state=0).fit(sxg.transform(Xd[gp_idx]), Rd[gp_idx,j]))
gp_train_s = time.time()-t0; gp_pred = make_gp_pred(gps, sxg)
sxm = StandardScaler().fit(Xd[tr_idx]); sym = StandardScaler().fit(Rd[tr_idx]); t0=time.time()
mlp_r = MLPRegressor(hidden_layer_sizes=(128,128), activation="tanh", max_iter=200, early_stopping=True, random_state=0,
                     learning_rate_init=1e-3, batch_size=256).fit(sxm.transform(Xd[tr_idx]), sym.transform(Rd[tr_idx]))
mlp_train_s = time.time()-t0; W = mlp_r.coefs_; B = mlp_r.intercepts_
def mlp_pred(q, qd, v):
    h = sxm.transform(np.hstack([q,qd,v]))
    for i,(w,b) in enumerate(zip(W,B)):
        h = h@w+b
        if i < len(W)-1: h = np.tanh(h)
    return sym.inverse_transform(h)
Xh, Rh = Xd[te_idx], Rd[te_idx]
gp_out=[g.predict(sxg.transform(Xh), return_std=True) for g in gps]
gp_mu=np.stack([o[0] for o in gp_out],-1); gp_sd=np.stack([o[1] for o in gp_out],-1); ml_mu=mlp_pred(Xh[:,:2],Xh[:,2:4],Xh[:,4:6])
resid_acc = dict(gp_rmse=np.sqrt(((Rh-gp_mu)**2).mean(0)), mlp_rmse=np.sqrt(((Rh-ml_mu)**2).mean(0)), gp_r2=r2(Rh,gp_mu), mlp_r2=r2(Rh,ml_mu),
                 cover95=(np.abs(Rh-gp_mu)<=1.96*gp_sd).mean(0), gp_train_s=gp_train_s, mlp_train_s=mlp_train_s, n_gp=len(gp_idx), n_mlp=len(tr_idx),
                 n_test=len(te_idx), resid_sd=Rh.std(0), mlp_epochs=mlp_r.n_iter_, gp_kernels=[str(g.kernel_) for g in gps])
print(resid_acc)
pickle.dump(dict(Rh=Rh, gp_mu=gp_mu, gp_sd=gp_sd, ml_mu=ml_mu, resid_acc=resid_acc, loss=mlp_r.loss_curve_), open(CACHE+"resid.pkl","wb"))
print("saved resid.pkl")

# ---- Monte Carlo ----
ctrls = {"PID": make_pid(), "CTC": make_ctc(Pn_mc,Kp=KP_CTC,Kv=KV_CTC),
         "CTC + MLP residual": make_ctc(Pn_mc,Kp=KP_CTC,Kv=KV_CTC,resid=mlp_pred), "CTC + GP residual": make_ctc(Pn_mc,Kp=KP_CTC,Kv=KV_CTC,resid=gp_pred)}
MC = {}
for name, c in ctrls.items():
    t0=time.time(); MC[name] = simulate(c, NMC, Pmc, T=10.0, speed=sp_mc, phase=ph_mc, seed=55); MC[name]["wall_s"]=time.time()-t0
    print(name, "RMSE mrad median %.3f  max-err median %.3f  energy median %.1f J" % (1e3*np.median(MC[name]["rmse"]), 1e3*np.median(MC[name]["emax"]), np.median(MC[name]["energy"])))
q1=np.zeros((1,2))+0.3; v1=np.zeros((1,2))+0.1; P1=nominal_params(1); ct_ms={}
for name, c in {"PID": make_pid(), "CTC": make_ctc(P1,Kp=KP_CTC,Kv=KV_CTC), "CTC + MLP residual": make_ctc(P1,Kp=KP_CTC,Kv=KV_CTC,resid=mlp_pred), "CTC + GP residual": make_ctc(P1,Kp=KP_CTC,Kv=KV_CTC,resid=gp_pred)}.items():
    st={"ei":np.zeros((1,2))}; t0=time.perf_counter()
    for _ in range(3000): c(q1,v1,q1,v1,v1,st,1e-3)
    ct_ms[name]=(time.perf_counter()-t0)/3000*1e3
print({k: round(v,4) for k,v in ct_ms.items()})
pickle.dump(dict(MC=MC, mp=mp_mc, fs=fs_mc, sp=sp_mc, ct_ms=ct_ms, KP=KP_CTC, KV=KV_CTC), open(CACHE+"mc.pkl","wb"))
GRID = {}
for name, c in {"PID": make_pid(), "CTC": make_ctc(Png,Kp=KP_CTC,Kv=KV_CTC), "CTC + MLP residual": make_ctc(Png,Kp=KP_CTC,Kv=KV_CTC,resid=mlp_pred),
                "CTC + GP residual": make_ctc(Png,Kp=KP_CTC,Kv=KV_CTC,resid=gp_pred)}.items():
    r = simulate(c, Ng, Pg, T=8.0, speed=SS.ravel(), phase=0.0, seed=77, log_every=1000)
    GRID[name] = dict(rmse=r["rmse"].reshape(PP.shape), energy=r["energy"].reshape(PP.shape))
print("grid done"); pickle.dump(dict(GRID=GRID, pg=pg, sg=sg), open(CACHE+"grid.pkl","wb"))
