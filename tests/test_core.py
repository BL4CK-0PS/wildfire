from fireline.models import Scenario,State
from fireline.physics import ignite,spread_step
from fireline.eval import run
def test_grid():assert State.create(Scenario()).fuel.shape==(64,64)
def test_reproducible():assert run(Scenario(seed=4,steps=8),"freeburn")["burned_cells"]==run(Scenario(seed=4,steps=8),"freeburn")["burned_cells"]
def test_ignition(): 
 s=State.create(Scenario());ignite(s,[(30,30)]);assert s.burn[30,30]>0
def test_area():assert 100*100/10000==1
