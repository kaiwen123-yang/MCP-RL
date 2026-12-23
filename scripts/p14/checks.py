"""Read-only preflight for the frozen pilots. No issuance, substitutes or policy fitting."""
import sys
import numpy as np
from . import b
from .branches import conditions, paired, check,read
from .trajectory import shape
from pathlib import Path

def check_schedules():
    rows,digest=b.load()
    stages={}
    parents=set()
    for k,r in rows.items():
        if r['kind']!='control':continue
        s,p,i=r['args']
        grid=list(conditions(s,p,i))
        n=sum(len(t[-1]) for t in grid)
        check(n==r['positions'] and n==len({(t[0],m) for t in grid for m in t[-1]}),'arms')
        stages[s]=stages.get(s,0)+n
        parents.add(p)
    check(stages=={2:384,3:288,4:720,5:432} and len(parents)==120,'counts')
    for cut in (.4,.52,.6):
        for a in (-.12,0.,.12):
            for q in (-.12,0.,.12):
                grid=np.linspace(0,1,1001)
                y=np.array([shape(x,cut,a,q) for x in grid])
                check(y[0]==0. and y[-1]==1. and np.min(np.diff(y))>0,'monotonicity')
                check(all(shape(x,cut,a,q)==shape(x,cut,a,0.) for x in grid if x<=cut),'pre-cut drift')
    print('registered',len(rows),stages,len(parents),digest)

def check_pilot(root):
    log=read(root/'contrasts.json')
    for pair in log['pairs']:
        left,right=[root/('run-'+pair[k]) for k in ('left','right')]
        m=paired(left,right,pair['bound_s'],log['origin'],pair['kind']=='hidden')
        check(m['equal'] and all(m[k]==pair[k] for k in ('command_first','grf_first','command_peak','grf_peak')),
              'causal pilot mismatch')
    print('recorded pilot',log['parent'],len(log['rows']),len(log['pairs']))

if __name__=='__main__':
    check_schedules()
    if len(sys.argv)==2:
        check_pilot(Path(sys.argv[1]))
