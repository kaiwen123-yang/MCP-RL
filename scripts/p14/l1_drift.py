"""Generate the small L1 engineering witness from the published Go2 recording."""
from .common import ROOT,check
from .motion_export import write
from . import k5_replay as k
import numpy as np,tempfile


def inspect(bag):
    clock,x,_,_,_,_,_=k.sample(bag[1:])
    rows=[]
    for mode in [1,2,4,5,6]:
        y=k.estimate(x[:6001],mode)
        for i in range(0,len(y)-50,50):
            s=slice(i,i+50)
            rows.append(dict(method=k.MODES[mode-1],t0_s=i*.002,t1_s=(i+50)*.002,points=50,
                vz_end=float(y[i+49,2]),vx_end=float(y[i+49,0]),vy_end=float(y[i+49,1]),
                kinematic_mean=float(np.mean(y[s,7])),active=int((y[s,7]>.05).sum()),
                input_z_mean=float(y[s,10].mean()),mean_estimated_force_sum=float(y[s,3:7].sum(1).mean())))
    check(len(rows)==600,'L1')
    write('k5/first-12s.csv',rows)
    return {}


if __name__=='__main__':
    from .common import sha
    check(sha(k.g2.RAW)==k.g2.CFG['sha256'],'input')
    with tempfile.TemporaryDirectory(dir=ROOT/'work')as d:k.go.read_trial(k.g2.RAW,1,d,handler=inspect)
