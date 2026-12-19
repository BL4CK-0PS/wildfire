from fastapi import FastAPI
from pydantic import BaseModel,Field
from .models import Scenario
from .eval import run,benchmark
app=FastAPI(title="THE FIRELINE Offline API")
class Req(BaseModel):
    seed:int=7;steps:int=Field(48,ge=1,le=500);policy:str="risk_aware"
@app.get("/api/health")
def health():return {"status":"ok","offline_core":True}
@app.post("/api/run")
def sim(q:Req):
    x=run(Scenario(seed=q.seed,steps=q.steps),q.policy)
    return {k:v for k,v in x.items() if k!="state"}
@app.post("/api/benchmark")
def bench(q:Req):return benchmark(q.steps,q.seed)
