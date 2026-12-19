import json,csv
from pathlib import Path
from .models import Scenario,State
from .physics import ignite,spread_step
from .agents import fleet,dispatch
def run(sc,policy):
    s=State.create(sc);ignite(s,sc.ignitions);units=fleet()
    for _ in range(sc.steps):
        dispatch(s,units,policy)
        for __ in range(sc.substeps):
            spread_step(s,sc)
            s.fuel*=1-np_clip(s.suppression*.02)
    surv=sum(not s.burned[r,c] for r,c in sc.assets)/len(sc.assets)
    return {"policy":policy,"seed":sc.seed,"burned_cells":int(s.burned.sum()),
            "burned_area_ha":float(s.burned.sum()),"asset_survival":surv,
            "resource_drops":sum(u.drops for u in units),"state":s}
def np_clip(a): 
    import numpy as np
    return np.clip(a,0,.05)
def benchmark(steps=48,seed=7,out="artifacts"):
    Path(out).mkdir(exist_ok=True,parents=True); rows=[]
    for p in ["freeburn","greedy","risk_aware"]:
        z=run(Scenario(seed=seed,steps=steps),p);rows.append({k:v for k,v in z.items() if k!="state"})
    (Path(out)/"benchmark.json").write_text(json.dumps(rows,indent=2))
    with open(Path(out)/"benchmark.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return rows
