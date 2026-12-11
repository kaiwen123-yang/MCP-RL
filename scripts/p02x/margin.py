"""Static spatial margin for RR, using the exact strip-wise area metric in p02/landing.py."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

SOLE=.001
HALF=np.sqrt(SOLE)/2


def floor_fraction(center, rect, err):
    widths=[]
    for i in (0,1):
        lo,hi=center[i]-err,center[i]+err
        edges=np.unique(rect[:,[i,i+2]])
        shifts=np.r_[edges-HALF,edges+HALF]
        x=np.unique(np.r_[lo,shifts[(shifts>lo)&(shifts<hi)],hi])[:,None]
        widths.append(np.maximum(0.,np.minimum(x+HALF,rect[:,i+2])-np.maximum(x-HALF,rect[:,i])))
    return float((widths[0]@widths[1].T).min()/SOLE)


def screen(root):
    out={}
    for d in sorted(root.glob("p01-v1-m*-s*-A")):
        for m in (0,1):
            for h in ("loaded","fresh"):
                folder=d/(h+"-"+str(m))
                f=folder/"result.json"
                r=json.loads(f.read_text())
                c=r["target_execution"]["chosen"]
                k=str(folder.relative_to(root))
                out[k]=dict(source=hashlib.sha256(f.read_bytes()).hexdigest(),chosen=c is not None)
                if c is None:
                    continue
                pos=np.array(c["intended_xy"])
                rect=np.array(r["registered_target"]["rectangles"])
                floors={str(mm):floor_fraction(pos,rect,mm*.001) for mm in (0,.5,1,2,5,10)}
                if abs(floors["0"]-c["planned_quick_overlap"])>1e-6:
                    raise ValueError(k)
                lo,hi=0.,.04
                for _ in range(20):
                    mid=(lo+hi)/2
                    if floor_fraction(pos,rect,mid)>=.2:
                        lo=mid
                    else:
                        hi=mid
                out[k].update(min_fraction=floors,box_limit_mm=lo*1000)
    if len(out)!=16:
        raise ValueError("require four parents and two histories for quick and protect")
    return dict(ok=True,simulation=False,rows=out)


if __name__=="__main__":
    print(json.dumps(screen(Path(sys.argv[1])),allow_nan=False))
