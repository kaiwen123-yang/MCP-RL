"""Run an immutable legacy evaluator with the declared public footprint visible to the same frozen actor."""
import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method");p.add_argument("seed",type=int);p.add_argument("version",type=int)
    p.add_argument("case",choices=["A","B"]);p.add_argument("stage",choices=["short","recovered"])
    p.add_argument("condition",choices=["U1","U2"]);a=p.parse_args()
    paths=[str(ROOT/"scripts"),str(ROOT/"scripts/w61/learning"),str(ROOT/"src"),str(ROOT/"work/upstreams/mujoco_mpc/python")]
    sys.path[:0]=paths
    os.environ["PYTHONPATH"]=os.pathsep.join(paths)
    os.chdir(ROOT)
    from w62.learning.final import native
    native(a.method,a.seed,a.version,a.case,a.stage,a.condition)


if __name__=="__main__":
    main()

