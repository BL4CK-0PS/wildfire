from dataclasses import dataclass
import numpy as np
N=64
@dataclass
class Scenario:
    seed:int=7
    steps:int=48
    wind_speed:float=5.0
    wind_dir_deg:float=90.0
    moisture:float=.25
    substeps:int=4
    ignitions:tuple=((32,20),)
    assets:tuple=((32,52),(12,48),(50,48))
@dataclass
class State:
    fuel:np.ndarray
    moisture:np.ndarray
    elevation:np.ndarray
    burn:np.ndarray
    intensity:np.ndarray
    burned:np.ndarray
    firebreak:np.ndarray
    suppression:np.ndarray
    tick:int=0
    @classmethod
    def create(cls,sc):
        rng=np.random.default_rng(sc.seed)
        return cls(rng.uniform(.45,1,(N,N)).astype("float32"),
          np.clip(sc.moisture+rng.normal(0,.06,(N,N)),.05,.8).astype("float32"),
          rng.normal(0,1,(N,N)).astype("float32"),np.zeros((N,N),np.float32),
          np.zeros((N,N),np.float32),np.zeros((N,N),bool),np.zeros((N,N),bool),
          np.zeros((N,N),np.float32))
@dataclass
class Unit:
    id:str; kind:str; row:int; col:int; speed:int; capacity:float
    remaining:float; cooldown:int=0; target:tuple|None=None; drops:int=0
