"""Two-link vertical-plane arm: batched dynamics (Eq. 3), RK4 simulator at 1 kHz, PID and computed-torque controllers.

Code taken verbatim from the simulation runs that produced the manuscript results."""
import numpy as np
g0 = 9.81
ARM = dict(l1=0.45, l2=0.35, m1=4.5, m2=2.8)
ARM["lc1"]=ARM["l1"]/2; ARM["lc2"]=ARM["l2"]/2
ARM["I1"]=ARM["m1"]*ARM["l1"]**2/12; ARM["I2"]=ARM["m2"]*ARM["l2"]**2/12

def link2_eff(m2, lc2, I2, l2, mp):
    m = m2+mp; lc = (m2*lc2 + mp*l2)/m
    I = I2 + m2*(lc2-lc)**2 + mp*(l2-lc)**2
    return m, lc, I

def dyn(q, qd, P):
    """Batch 2-link vertical-plane dynamics. P: dict of arrays (N,) -> M (N,2,2), h (N,2) = C qd + G"""
    m1,l1,lc1,I1 = P["m1"],P["l1"],P["lc1"],P["I1"]
    m2,lc2,I2 = link2_eff(P["m2"],P["lc2"],P["I2"],P["l2"],P["mp"])
    c2 = np.cos(q[:,1]); s2 = np.sin(q[:,1])
    M11 = I1 + I2 + m1*lc1**2 + m2*(l1**2 + lc2**2 + 2*l1*lc2*c2)
    M12 = I2 + m2*(lc2**2 + l1*lc2*c2); M22 = I2 + m2*lc2**2 + 0*c2
    hh = m2*l1*lc2*s2
    C1 = -hh*(2*qd[:,0]*qd[:,1] + qd[:,1]**2); C2 = hh*qd[:,0]**2
    G1 = (m1*lc1 + m2*l1)*g0*np.cos(q[:,0]) + m2*lc2*g0*np.cos(q[:,0]+q[:,1])
    G2 = m2*lc2*g0*np.cos(q[:,0]+q[:,1])
    M = np.stack([np.stack([M11,M12],-1), np.stack([M12,M22],-1)],-2)
    return M, np.stack([C1+G1, C2+G2],-1)

def friction(qd, P):
    return P["Fv"]*qd + P["Fc"]*np.tanh(qd/0.01)

def plant_params(N, mp, fric_scale=1.0, rng=None, mass_jitter=0.0):
    P = {k: np.full(N, float(v)) for k,v in ARM.items()}
    P["mp"] = np.broadcast_to(np.asarray(mp, float), (N,)).copy()
    fs = np.broadcast_to(np.asarray(fric_scale,float),(N,))
    P["Fv"] = np.stack([1.2*fs, 0.8*fs],-1); P["Fc"] = np.stack([1.5*fs, 1.0*fs],-1)
    return P

def nominal_params(N):
    P = {k: np.full(N, float(v)) for k,v in ARM.items()}
    P["m1"] *= 0.9; P["m2"] *= 1.1; P["I1"]*=0.9; P["I2"]*=1.1   # +/-10 % CAD mismatch
    P["mp"] = np.zeros(N); return P

def ref_traj(t, speed, phase=0.0):
    """t scalar, speed (N,), returns qd, qdd_d, qddd (N,2)"""
    w = 2*np.pi*0.25*speed
    a = np.array([0.8, 0.6]); b = np.array([0.3, 0.25]); off = np.array([-0.6, 1.2])
    th = w*t + phase
    q  = off + np.stack([a[0]*np.sin(th) + b[0]*np.sin(2.3*th), a[1]*np.cos(1.5*th) + b[1]*np.sin(3.1*th)],-1)
    dq = w[:,None]*np.stack([a[0]*np.cos(th) + 2.3*b[0]*np.cos(2.3*th), -1.5*a[1]*np.sin(1.5*th) + 3.1*b[1]*np.cos(3.1*th)],-1)
    ddq= (w**2)[:,None]*np.stack([-a[0]*np.sin(th) - 2.3**2*b[0]*np.sin(2.3*th), -1.5**2*a[1]*np.cos(1.5*th) - 3.1**2*b[1]*np.sin(3.1*th)],-1)
    return q, dq, ddq

def fwd(q, qd, tau, P):
    M, h = dyn(q, qd, P)
    return np.linalg.solve(M, (tau - h - friction(qd, P))[...,None])[...,0]

def simulate(ctrl, N, P, T=10.0, dt=1e-3, speed=1.0, phase=0.0, noise=(1e-4,1e-3), seed=0, log_every=10, tau_max=(120.,60.)):
    rng = np.random.default_rng(seed)
    speed = np.broadcast_to(np.asarray(speed,float),(N,)).copy()
    phase = np.broadcast_to(np.asarray(phase,float),(N,)).copy()
    q, qd, _ = ref_traj(0.0, speed, phase); q = q + 0.02; qd = qd.copy()
    st = {"ei": np.zeros((N,2))}
    nsteps = int(round(T/dt)); E=[]; TAU=[]; Qlog=[]; Rlog=[]; tl=[]
    energy = np.zeros(N); sq = np.zeros(N); emax = np.zeros(N); tsq=np.zeros(N)
    tmx = np.array(tau_max)
    for k in range(nsteps):
        t = k*dt
        qr, dqr, ddqr = ref_traj(t, speed, phase)
        qm = q + noise[0]*rng.standard_normal(q.shape); qdm = qd + noise[1]*rng.standard_normal(qd.shape)
        tau = np.clip(ctrl(qm, qdm, qr, dqr, ddqr, st, dt), -tmx, tmx)
        # RK4 with zero-order hold torque
        k1q, k1v = qd, fwd(q, qd, tau, P)
        k2q, k2v = qd+0.5*dt*k1v, fwd(q+0.5*dt*k1q, qd+0.5*dt*k1v, tau, P)
        k3q, k3v = qd+0.5*dt*k2v, fwd(q+0.5*dt*k2q, qd+0.5*dt*k2v, tau, P)
        k4q, k4v = qd+dt*k3v, fwd(q+dt*k3q, qd+dt*k3v, tau, P)
        q = q + dt/6*(k1q+2*k2q+2*k3q+k4q); qd = qd + dt/6*(k1v+2*k2v+2*k3v+k4v)
        e = qr - q
        if t >= 1.0:   # exclude initial transient from metrics
            en = np.linalg.norm(e,axis=1); sq += en**2; emax = np.maximum(emax, en)
            energy += np.sum(np.abs(tau*qd),1)*dt; tsq += np.sum(tau**2,1)*dt
        if k % log_every == 0:
            tl.append(t); E.append(e.copy()); TAU.append(tau.copy()); Qlog.append(q.copy()); Rlog.append(qr.copy())
    nm = int(round((T-1.0)/dt))
    return dict(rmse=np.sqrt(sq/nm), emax=emax, energy=energy, tau_rms=np.sqrt(tsq/(T-1.0)),
                t=np.array(tl), e=np.array(E), tau=np.array(TAU), q=np.array(Qlog), qr=np.array(Rlog))

# ---- controllers ----
def make_pid(Kp=(400.,250.), Ki=(200.,120.), Kd=(40.,25.)):
    Kp, Ki, Kd = map(np.asarray, (Kp, Ki, Kd))
    def c(q, qd, qr, dqr, ddqr, st, dt):
        e = qr-q; st["ei"] = st["ei"] + e*dt
        return Kp*e + Ki*st["ei"] + Kd*(dqr-qd)
    return c

def make_ctc(Pn, Kp=100., Kv=20., resid=None):
    def c(q, qd, qr, dqr, ddqr, st, dt):
        v = ddqr + Kv*(dqr-qd) + Kp*(qr-q)
        M, h = dyn(q, qd, Pn)
        tau = (M @ v[...,None])[...,0] + h
        if resid is not None: tau = tau + resid(q, qd, v)
        return tau
    return c
