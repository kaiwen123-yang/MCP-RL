"""Run the registered R12 qualification in its immutable mission executor."""
import os
from pathlib import Path
import sys


if __name__=="__main__":
    method,seed,version,case,stage,condition=sys.argv[1:]
    if stage not in ("E30","E60","E300","E600") or condition!="nominal":
        raise ValueError("The original route evaluator requires a native stage and nominal entry")
    root=Path(__file__).resolve().parents[3]
    paths=[root/"scripts",root/"scripts/w61/learning",root/"src",root/"work/upstreams/mujoco_mpc/python"]
    sys.path[:0]=map(str,paths)
    os.environ["PYTHONPATH"]=os.pathsep.join(map(str,paths))
    os.chdir(root)
    from w62.learning.final import native
    native(method,int(seed),int(version),case,stage,condition)

