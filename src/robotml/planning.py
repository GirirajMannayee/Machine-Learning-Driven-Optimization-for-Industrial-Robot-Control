"""Planar two-link work-cell planning: collision checking, RRT / RRT* / LS-RRT* (learned sampler hook) and PRM.

Code taken verbatim from the planning run that produced the manuscript results."""
import numpy as np, time, heapq
L1, L2, RL = 0.45, 0.35, 0.03
LO, HI = -np.pi, np.pi
FIXED = [(0.42, 0.38, 0.08), (-0.28, 0.46, 0.09), (0.10, -0.58, 0.08)]   # pillar, fixture, conveyor post

def make_env(rng):
    obs = list(FIXED)
    while len(obs) < 5:
        r = rng.uniform(0.30, 0.75); a = rng.uniform(-np.pi, np.pi); R = rng.uniform(0.04, 0.08)
        x, y = r*np.cos(a), r*np.sin(a)
        if all(np.hypot(x-o[0], y-o[1]) > R+o[2]+0.04 for o in obs): obs.append((x,y,R))
    return np.array(obs)

def seg_circle_hit(P0, P1, C, R):
    d = P1-P0; dd = (d**2).sum(1)[:,None]+1e-12
    t = np.clip(((C[None,:,:]-P0[:,None,:])*d[:,None,:]).sum(2)/dd, 0, 1)
    proj = P0[:,None,:] + t[...,None]*d[:,None,:]
    return (np.hypot(*(proj-C[None]).transpose(2,0,1)) < (R+RL)[None,:]).any(1)
def in_collision(Q, obs):
    Q = np.atleast_2d(Q); C = obs[:,:2]; R = obs[:,2]
    e = np.stack([L1*np.cos(Q[:,0]), L1*np.sin(Q[:,0])],1)
    w = e + np.stack([L2*np.cos(Q[:,0]+Q[:,1]), L2*np.sin(Q[:,0]+Q[:,1])],1)
    return seg_circle_hit(np.zeros_like(e), e, C, R) | seg_circle_hit(e, w, C, R)
class Counter: n=0
def edge_free(a, b, obs, res=0.03):
    n = max(2, int(np.ceil(np.linalg.norm(b-a)/res))+1)
    Q = a + np.linspace(0,1,n)[:,None]*(b-a); Counter.n += n
    return not in_collision(Q, obs).any()
def steer(a, b, eta):
    d = b-a; L = np.linalg.norm(d); return b.copy() if L <= eta else a + d/L*eta

def rrt_star(s, g, obs, n_iter=1500, eta=0.35, star=True, sampler=None, goal_bias=0.05, rng=None, trace=False):
    Counter.n = 0; t0 = time.perf_counter()
    V = np.zeros((n_iter+2,2)); V[0]=s; par=[-1]; cost=[0.0]; nv=1; children=[[]]
    best = np.inf; goal_parent=None; t_first=np.nan; it_first=np.nan; hist=[]
    for it in range(n_iter):
        u = rng.random()
        if u < goal_bias: x = g.copy()
        elif sampler is not None and u < 0.5+goal_bias: x = sampler(rng)
        else: x = rng.uniform(LO, HI, 2)
        i_near = int(np.argmin(np.linalg.norm(V[:nv]-x, axis=1)))
        xn = steer(V[i_near], x, eta); added=False
        if not in_collision(xn, obs)[0]:
            Counter.n += 1
            if star:
                rad = min(4.8*np.sqrt(np.log(nv+1)/(nv+1)), 0.9)
                nb = np.where(np.linalg.norm(V[:nv]-xn,axis=1) <= rad)[0]
                p = None
                for j in sorted(nb, key=lambda j: cost[j]+np.linalg.norm(V[j]-xn)):
                    if edge_free(V[j], xn, obs): p = j; break
            else:
                p = i_near if edge_free(V[i_near], xn, obs) else None; nb=[]
            if p is not None:
                V[nv]=xn; par.append(p); children.append([]); children[p].append(nv)
                cost.append(cost[p]+np.linalg.norm(V[p]-xn)); k=nv; nv+=1; added=True
                if star:
                    for j in nb:
                        c_new = cost[k]+np.linalg.norm(V[j]-xn)
                        if c_new + 1e-9 < cost[j] and edge_free(xn, V[j], obs):
                            children[par[j]].remove(j); par[j]=k; children[k].append(j)
                            delta = cost[j]-c_new; stack=[j]
                            while stack:
                                a_=stack.pop(); cost[a_]-=delta; stack.extend(children[a_])
                dg = np.linalg.norm(xn-g)
                if dg <= eta and edge_free(xn, g, obs):
                    if goal_parent is None or cost[k]+dg < cost[goal_parent]+np.linalg.norm(V[goal_parent]-g):
                        goal_parent = k
                    if np.isnan(t_first): t_first = time.perf_counter()-t0; it_first = it
        if goal_parent is not None: best = cost[goal_parent]+np.linalg.norm(V[goal_parent]-g)
        if trace: hist.append(best)
        if (not star) and goal_parent is not None: break
    T = time.perf_counter()-t0; path=None
    if goal_parent is not None:
        path=[g]; j=goal_parent
        while j!=-1: path.append(V[j]); j=par[j]
        path=np.array(path[::-1])
    return dict(ok=goal_parent is not None, cost=best if goal_parent is not None else np.nan, t_first=t_first, t_total=T,
                checks=Counter.n, nodes=nv, path=path, hist=np.array(hist) if trace else None, it_first=it_first)

def prm(s, g, obs, n=500, k=10, rng=None):
    Counter.n=0; t0=time.perf_counter()
    S = rng.uniform(LO,HI,(n*2,2)); S = S[~in_collision(S,obs)][:n]; Counter.n += 2*n
    V = np.vstack([s,g,S]); N=len(V); D = np.linalg.norm(V[:,None]-V[None],axis=2)
    adj=[dict() for _ in range(N)]
    for i in range(N):
        for j in np.argsort(D[i])[1:k+1]:
            if j not in adj[i] and edge_free(V[i],V[j],obs): adj[i][j]=D[i,j]; adj[j][i]=D[i,j]
    dist=np.full(N,np.inf); dist[0]=0; prev=np.full(N,-1); pq=[(0.0,0)]
    while pq:
        d,u=heapq.heappop(pq)
        if d>dist[u]: continue
        if u==1: break
        for v,w in adj[u].items():
            if d+w<dist[v]: dist[v]=d+w; prev[v]=u; heapq.heappush(pq,(d+w,v))
    T=time.perf_counter()-t0; ok=bool(np.isfinite(dist[1])); path=None
    if ok:
        path=[V[1]]; j=1
        while prev[j]!=-1: j=prev[j]; path.append(V[j])
        path=np.array(path[::-1])
    return dict(ok=ok, cost=float(dist[1]) if ok else np.nan, t_first=T if ok else np.nan, t_total=T, checks=Counter.n, nodes=N, path=path)

