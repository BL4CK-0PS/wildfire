import numpy as np
from .models import Unit
from .physics import shift
def fleet():
    return [Unit("E1","engine",8,8,1,100,100),Unit("E2","engine",55,8,1,100,100),
            Unit("D1","dozer",8,55,1,140,140),Unit("C1","crew",55,55,1,70,70),
            Unit("A1","aerial",32,4,3,160,160)]
def risk(s):
    hot=((s.burn>0)&(s.burn<1)).astype(float); n=np.zeros_like(s.burn)
    for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]: n+=shift(hot,dr,dc)
    return n*s.fuel*(1-s.moisture)
def dispatch(s,units,policy):
    if policy=="freeburn": return
    r=risk(s); cells=np.argwhere(r>0)
    if not len(cells): return
    targets=sorted(((float(r[y,x]),int(y),int(x)) for y,x in cells),reverse=True)
    used=set()
    for u in units:
        if u.cooldown: u.cooldown-=1;continue
        if u.remaining<=0: u.remaining=u.capacity;u.cooldown=2;continue
        if u.target is None or r[u.target]<=0:
            u.target=next(((y,x) for _,y,x in targets if (y,x) not in used),None)
        if u.target is None: continue
        y,x=u.target;used.add(u.target)
        u.row+=int(np.sign(y-u.row))*min(u.speed,abs(y-u.row))
        u.col+=int(np.sign(x-u.col))*min(u.speed,abs(x-u.col))
        if (u.row,u.col)==(y,x):
            s.suppression[y,x]=min(1,s.suppression[y,x]+.5);s.intensity[y,x]*=.45
            u.remaining-=10;u.drops+=1;u.cooldown=1
            if s.intensity[y,x]<.15:u.target=None
