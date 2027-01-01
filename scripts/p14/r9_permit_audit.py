"""Offline permission symmetry diagnostic on already saved R9 trajectories.

Only gate scores are compared. Original poses, consumer clocks, subsequent
actions and physics are never replaced or extended.
"""
import csv
from collections import defaultdict
import sys
import numpy as np
from . import j2, s3_fit
from . import r9 as p
from .r9_mirror_split import flip
from .r9_trace_audit import FULL, BASE
from .r9_forecast import REV
from .common import check,sha

def features(e,a,t):
    values=np.column_stack((e[:,4:8],a[:,:4],a[:,8:14],e[:,2:4]))
    return np.concatenate([values[t-j]for j in range(3)],axis=1).astype('f8')

def alternatives(x,weights):
    primary=s3_fit.reference(x,weights)
    reflected=s3_fit.reference(flip(x),weights)[:,::-1]
    return dict(raw=primary,conservative=np.minimum(primary,reflected),
                average=(primary+reflected)/2,reflected=reflected)

def observed(loads,t,side):
    a=loads[t[:,None]-np.arange(3)[None,:],side[:,None]]
    b=loads[t[:,None]-np.arange(3)[None,:],3-side[:,None]]
    return ((a>=.10*149.17486248)&(b>=.10*149.17486248)).all(1)&((a[:,0]+b[:,0])>=.65*149.17486248)

def audit(file,weights):
    with np.load(file,allow_pickle=False)as z:
        h=z['history']
        eligible=(h[:,7:11]==1).all(1)
        ticks=np.flatnonzero(eligible & (np.arange(len(h))>=2))
        if not len(ticks):return dict(n=0)
        d=h[ticks,2].astype(int)
        check(np.isin(d,[0,1]).all(),'diagonal')
        X=features(z['estimate'],z['correction'],ticks)
        truth=observed(z['loads'],ticks,d)
        old=h[ticks,6]>0
        u=alternatives(X,weights)
        pos=np.arange(len(d))
        replay=u['raw'][pos,d]
        error=float(abs(replay-h[ticks,4+d]).max())
        check(error<.0001,'unexpected support inputs')
        out=dict(n=len(ticks),supported=int(truth.sum()),replay_max_error=error,
                 replay_label_error=int(np.sum((replay>=.9)!=old)))
        for name in ('raw','conservative','average','reflected'):
            flag=old if name=='raw' else u[name][pos,d]>=.9
            out[name+'_allow']=int(flag.sum())
            out[name+'_false_allow']=int((flag&~truth).sum())
            out[name+'_false_reject']=int((~flag&truth).sum())
            out[name+'_gain']=int((flag&~old).sum())
            out[name+'_loss']=int((~flag&old).sum())
        return out

def cases():
    w=p.ct.root(REV)
    weights=j2.params()['obs']
    check(weights[17]==4 and weights[18]==.9,'S3 mode')
    for kind,stop in [('mirror',None),*BASE.items()]:
        for i in p.sim.BLOCKS[kind]:
            if stop and i>=stop:continue
            for c in p.sim.cells(kind):
                job=p.key(i,c)
                info=p.ct.verified(REV,p.LABEL,job)
                for slot,g in enumerate(info['groups']):
                    if kind=='mirror' and (g['layout']!='bare' or g['dynamics']!='original'):continue
                    record=next(t for t in g['rows']if t['variant']==('rule'if kind=='mirror'else FULL))
                    file=w/job/('field-'+str(slot))/(record['saved_as']+'.npz')
                    check(sha(file)==record['trajectory_sha256'],'trajectory')
                    yield dict(group=kind+'_'+str(g['mission']['speed']),parent=i,slot=slot,
                        cell=g['mission']['cell'],bend=g['mission']['bend'],**audit(file,weights))

if __name__=='__main__':
    rows=list(cases())
    writer=csv.DictWriter(sys.stdout,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
