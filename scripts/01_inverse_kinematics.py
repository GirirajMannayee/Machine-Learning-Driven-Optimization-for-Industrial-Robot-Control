"""Experiment 1: MLP inverse kinematics for the UR5 and comparison of DLS, multi-start DLS, MLP-only and MLP+DLS (Section 4.1).
Runtime about 3-4 min on two CPU cores. Output: ik_res.pkl."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from robotml.config import CACHE, RAW, BUILD
import numpy as np, time, pickle
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from robotml.ur5 import *

rng = np.random.default_rng(7)
def sample_q(n): return LO + (HI-LO)*rng.random((n,6))

Qtr = sample_q(60000); Xtr = pose_feat(fk_batch(Qtr)); Ytr = np.hstack([np.sin(Qtr), np.cos(Qtr)])
Qte = sample_q(500);  Xte = pose_feat(fk_batch(Qte)); Tte = fk_batch(Qte)


ik_lc = []; models = {}
for n in [2500, 5000, 10000, 20000, 40000, 60000]:
    sx = StandardScaler().fit(Xtr[:n])
    m = MLPRegressor(hidden_layer_sizes=(256,256,128), activation="relu", learning_rate_init=1e-3,
                     batch_size=256, max_iter=150, early_stopping=True, n_iter_no_change=12, random_state=0)
    t0=time.time(); m.fit(sx.transform(Xtr[:n]), Ytr[:n]); ttr=time.time()-t0
    Qp = decode(m.predict(sx.transform(Xte)))
    Tp = fk_batch(Qp); perr = np.linalg.norm(Tp[:,:3,3]-Tte[:,:3,3], axis=1)
    ik_lc.append(dict(n=n, median_pos_mm=float(np.median(perr)*1e3), mean_pos_mm=float(perr.mean()*1e3),
                      p90_pos_mm=float(np.percentile(perr,90)*1e3), train_s=ttr, epochs=m.n_iter_))
    models[n]=(sx,m)
    print(ik_lc[-1])

sx, mlp = models[60000]
mid = (LO+HI)/2
res = {k: dict(pos=[],ori=[],it=[],ok=[],ms=[]) for k in ["DLS (home seed)","DLS (5 random restarts)","MLP only","MLP + DLS (hybrid)"]}
rng2 = np.random.default_rng(11)
def rec(k, ep, eo, it, ok, ms):
    r=res[k]; r["pos"].append(ep); r["ori"].append(eo); r["it"].append(it); r["ok"].append(ok); r["ms"].append(ms)
for j in range(len(Qte)):
    Td = Tte[j]
    t0=time.perf_counter(); q,it,ep,eo,ok = dls_ik(Td, mid); rec("DLS (home seed)",ep,eo,it,ok,(time.perf_counter()-t0)*1e3)
    t0=time.perf_counter(); tot=0
    for r_ in range(5):
        q0 = LO+(HI-LO)*rng2.random(6) if r_>0 else mid
        q,it,ep,eo,ok = dls_ik(Td, q0, maxit=60); tot+=it
        if ok: break
    rec("DLS (5 random restarts)",ep,eo,tot,ok,(time.perf_counter()-t0)*1e3)
    t0=time.perf_counter(); qp = decode(mlp.predict(sx.transform(Xte[j:j+1])))[0]; ms_pred=(time.perf_counter()-t0)*1e3
    _,ep,eo = pose_err(frames(qp)[-1], Td); rec("MLP only",ep,eo,0,(ep<1e-4 and eo<1e-3),ms_pred)
    t0=time.perf_counter(); q,it,ep,eo,ok = dls_ik(Td, qp); rec("MLP + DLS (hybrid)",ep,eo,it,ok,(time.perf_counter()-t0)*1e3+ms_pred)
import pandas as pd
rows=[]
for k,r in res.items():
    pos=np.array(r["pos"])*1e3; ori=np.degrees(r["ori"]); it=np.array(r["it"]); ok=np.array(r["ok"]); ms=np.array(r["ms"])
    rows.append(dict(Method=k, Success_rate_pct=100*ok.mean(), Median_pos_err_mm=np.median(pos), P95_pos_err_mm=np.percentile(pos,95),
                     Median_ori_err_deg=np.median(ori), Mean_iterations=it.mean(), Median_time_ms=np.median(ms), P95_time_ms=np.percentile(ms,95)))
ik_tab = pd.DataFrame(rows); print(ik_tab.round(4).to_string())
pickle.dump(dict(res=res, ik_lc=ik_lc, loss=mlp.loss_curve_, val=mlp.validation_scores_), open(CACHE+"ik_res.pkl","wb"))
print("saved", CACHE+"ik_res.pkl")
