import argparse
from .eval import benchmark
p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True);b=s.add_parser("benchmark")
b.add_argument("--steps",type=int,default=48);b.add_argument("--seed",type=int,default=7)
a=p.parse_args()
if a.cmd=="benchmark":
    for x in benchmark(a.steps,a.seed):print(x)
