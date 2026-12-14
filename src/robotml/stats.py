"""Statistics helpers used in the paper: Cliff's delta, paired bootstrap interval and Holm correction."""
import numpy as np

def cliffs(a,b):
    a=np.asarray(a); b=np.asarray(b); return ((a[:,None]>b[None]).sum()-(a[:,None]<b[None]).sum())/(len(a)*len(b))
def boot_ci(a,b,f=cliffs,B=2000,seed=0):
    r=np.random.default_rng(seed); n=len(a); v=[]
    for _ in range(B):
        i=r.integers(n,size=n); v.append(f(a[i],b[i]))   # paired resampling
    return np.percentile(v,[2.5,97.5])
def holm(p):
    p=np.asarray(p); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for k,i in enumerate(o): run=max(run,(m-k)*p[i]); adj[i]=min(1,run)
    return adj
def mi(x,s=1): x=np.asarray(x)*s; return f"{np.median(x):.2f} [{np.percentile(x,25):.2f}–{np.percentile(x,75):.2f}]"
