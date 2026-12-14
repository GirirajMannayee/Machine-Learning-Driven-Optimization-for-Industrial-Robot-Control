"""UR5 kinematics: standard DH forward kinematics, pose features, geometric Jacobian and damped least-squares IK.

Code taken verbatim from the simulation runs that produced the manuscript results."""
import numpy as np

# ---------- Exp 1: UR5 kinematics (standard DH, Universal Robots published values) ----------
DH_d = np.array([0.089159, 0, 0, 0.10915, 0.09465, 0.0823])
DH_a = np.array([0, -0.425, -0.39225, 0, 0, 0])
DH_al = np.array([np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0])

def fk_batch(Q):
    """Q: (N,6) -> T (N,4,4)"""
    N = Q.shape[0]; T = np.tile(np.eye(4), (N,1,1))
    for i in range(6):
        ct, st = np.cos(Q[:,i]), np.sin(Q[:,i]); ca, sa = np.cos(DH_al[i]), np.sin(DH_al[i])
        A = np.zeros((N,4,4))
        A[:,0,0]=ct; A[:,0,1]=-st*ca; A[:,0,2]=st*sa; A[:,0,3]=DH_a[i]*ct
        A[:,1,0]=st; A[:,1,1]=ct*ca; A[:,1,2]=-ct*sa; A[:,1,3]=DH_a[i]*st
        A[:,2,1]=sa; A[:,2,2]=ca; A[:,2,3]=DH_d[i]; A[:,3,3]=1
        T = T @ A
    return T

def pose_feat(T):  # position + first two rotation columns (continuous 6D rep.)
    return np.hstack([T[:,:3,3], T[:,:3,0], T[:,:3,1]])

# joint ranges: one elbow/wrist branch to avoid multi-solution ambiguity
LO = np.array([-np.pi, -np.pi*0.9, 0.2, -np.pi, 0.2, -np.pi])
HI = np.array([ np.pi, -0.2,        np.pi*0.85, np.pi, np.pi-0.2, np.pi])
def pose_err(T, Td):
    ep = Td[:3,3]-T[:3,3]
    Re = Td[:3,:3] @ T[:3,:3].T
    ang = np.arccos(np.clip((np.trace(Re)-1)/2, -1, 1))
    if ang < 1e-9: eo = np.zeros(3)
    else: eo = ang/(2*np.sin(ang))*np.array([Re[2,1]-Re[1,2], Re[0,2]-Re[2,0], Re[1,0]-Re[0,1]])
    return np.hstack([ep, eo]), np.linalg.norm(ep), ang


def decode(Y): return np.arctan2(Y[:,:6], Y[:,6:])


def frames(q):
    T = np.eye(4); Ts=[T]
    for i in range(6):
        ct, st = np.cos(q[i]), np.sin(q[i]); ca, sa = np.cos(DH_al[i]), np.sin(DH_al[i])
        A = np.array([[ct,-st*ca,st*sa,DH_a[i]*ct],[st,ct*ca,-ct*sa,DH_a[i]*st],[0,sa,ca,DH_d[i]],[0,0,0,1.]])
        T = T@A; Ts.append(T)
    return Ts
def jac_geo(Ts):
    pe = Ts[-1][:3,3]; J = np.zeros((6,6))
    for i in range(6):
        z = Ts[i][:3,2]; p = Ts[i][:3,3]
        J[:3,i] = np.cross(z, pe-p); J[3:,i] = z
    return J
def dls_ik(Td, q0, lam=0.05, maxit=150, tol_p=1e-4, tol_o=1e-3):
    q = q0.copy()
    for it in range(maxit+1):
        Ts = frames(q); e, ep, eo = pose_err(Ts[-1], Td)
        if ep < tol_p and eo < tol_o: return q, it, ep, eo, True
        if it == maxit: break
        J = jac_geo(Ts)
        q = q + J.T @ np.linalg.solve(J@J.T + lam**2*np.eye(6), e)
    return q, maxit, ep, eo, False

