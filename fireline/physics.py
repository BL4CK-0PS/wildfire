import numpy as np
from .models import State,N
def shift(a,dr,dc):
    out=np.zeros_like(a); r0=max(0,dr);r1=N+min(0,dr);c0=max(0,dc);c1=N+min(0,dc)
    out[r0:r1,c0:c1]=a[r0-dr:r1-dr,c0-dc:c1-dc]
    return out
def ignite(s,cells):
    for r,c in cells:
        if 0<=r<N and 0<=c<N and s.fuel[r,c]>0:
            s.burn[r,c]=.01;s.intensity[r,c]=1
def spread_step(s,sc):
    active=(s.burn>0)&(s.burn<1)
    theta=np.deg2rad(sc.wind_dir_deg); pmax=np.zeros_like(s.burn)
    for dr,dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1),
                  (-2,0),(2,0),(0,-2),(0,2),(-2,-1),(-2,1),(2,-1),(2,1)]:
        bearing=np.arctan2(dc,-dr); align=np.cos(bearing-theta); dist=np.hypot(dr,dc)
        wind=np.exp(np.clip(.12*sc.wind_speed*align,-.5,1.2))
        slope=np.exp(np.clip(.12*(shift(s.elevation,dr,dc)-s.elevation),-.4,.4))
        p=np.clip(.10*wind*slope*(1-s.moisture)*s.fuel/dist,0,.65)
        pmax=np.maximum(pmax,shift(active.astype(float),dr,dc)*p)
    rng=np.random.default_rng(sc.seed+s.tick*1009)
    new=(s.burn==0)&(s.fuel>0)&(~s.firebreak)&(rng.random((N,N))<pmax)
    s.burn[new]=.01;s.intensity[new]=pmax[new]*5
    s.burn[active]+=.10;s.burn=np.clip(s.burn,0,1)
    s.fuel*=1-s.burn*.012;s.burned|=s.burn>=.2;s.intensity*=.92;s.tick+=1
