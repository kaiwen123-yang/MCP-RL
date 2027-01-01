"""Find the first observed departure on a mirror pair. Times are in 2 ms ticks."""
import csv
import sys
import numpy as np
from .common import sha,check
from . import r9 as p, j2, s3_fit
from .r9_forecast import REV

def first(flag):
    pos=np.flatnonzero(flag)
    return int(pos[0]) if len(pos) else -1

def difference(left,right):
    n=min(len(left['command']),len(right['command']))
    perm=[1,0,3,2]
    x=left['command'][:n]
    y=right['command'][:n].reshape(n,4,3)[:,perm,:].copy()
    y[:,:,0]*=-1.
    du=abs(x-y.reshape(n,12)).max(1)
    def forces(key):
        a=left[key][:n];b=right[key][:n]
        if key=='estimate':a=a[:,4:8];b=b[:,4:8]
        return np.abs(a-b[:,perm]).max(1)
    lines=left['history'][:n,6:11]!=right['history'][:n,6:11]
    foot_left=left['events'][:n,7:11]
    foot_right=right['events'][:n,7:11][:,perm]
    contact=first((foot_left!=foot_right).any(1))
    u=first(du>.001)
    a,b=left['clock'][:n],right['clock'][:n]
    masks=[first(v)for v in lines.T]
    discrete=first((a[:,1:5]!=b[:,1:5]).any(1))
    return dict(ticks=n,actuator_1mrad=u,actuator_10mrad=first(du>.01),
                load_1N=first(forces('loads')>1.),estimate_1N=first(forces('estimate')>1.),
                estimate_contact=contact,permit=masks[0],measured=masks[1],plan=masks[2],
                ready=masks[3],due=masks[4],lift=first(left['events'][:n,1]!=right['events'][:n,1]),
                trigger_clock=discrete,at_split_diff=float(du[u]) if u>=0 else None)

def flip(x):
    y=x.copy().reshape(-1,3,16)
    y[:,:,:8]=y[:,:,[1,0,3,2,5,4,7,6]]
    y[:,:,[9,12]]*=-1
    return y.reshape(-1,48)

def features(u,t):
    x=u['estimate'][t-2:t+1][::-1]
    a=u['correction'][t-2:t+1][::-1]
    return np.column_stack((x[:,4:8],a[:,:4],a[:,8:14],x[:,2:4])).astype('f8').reshape(1,48)

def analyze(left,right,t,weights):
    if t<2:return {}
    x=features(left,t);y=features(right,t)
    out={}
    for label,u,f in (('left',left,x),('right',right,y)):
        z=u['history'][t]
        d=int(z[2])
        measured=u['loads'][t-2:t+1][:,[d,3-d]]
        real=bool((measured>=.10*149.17486248).all() and measured[-1].sum()>=.65*149.17486248)
        predicted=s3_fit.reference(f,weights)[0,d]
        twin=s3_fit.reference(flip(f),weights)[0,1-d]
        out.update({label+'_'+k:v for k,v in dict(
            diagonal=d,score=float(z[4+d]),stored_permit=int(z[6]),
            prereq=int(np.all(z[7:11]==1)),lift=int(u['events'][t,1]),physical=int(real),
            threshold=float(weights[18]),replay=float(predicted),reflected=float(twin)).items()})
    out['input_sup_error']=float(np.abs(flip(x)-y).max())
    return out

def records():
    w=p.ct.root(REV)
    weights=j2.params()['obs']
    check(weights[17]==4 and weights[18]==.9,'S3 version')
    for i in p.sim.BLOCKS['mirror']:
        pairs={}
        for cell in range(4):
            k=p.key(i,cell)
            job=p.ct.verified(REV,p.LABEL,k)
            for slot in [0,5,10,15]:
                g=job['groups'][slot]
                check(g['layout']=='bare' and g['dynamics']==p.sim.DYN[slot//5],'group identity')
                r=next(t for t in g['rows'] if t['variant']=='rule')
                file=w/k/('field-'+str(slot))/(r['saved_as']+'.npz')
                check(sha(file)==r['trajectory_sha256'],'trajectory checksum')
                with np.load(file,allow_pickle=False)as trace:
                    arrays={k:trace[k]for k in ['command','loads','events','estimate','history','clock','correction']}
                pairs[cell,slot]=arrays
        for cell in range(4):
            for slot in (0,5,10,15):
                left=pairs[cell,0 if slot!=15 else 15];right=pairs[3-cell,slot]
                row=dict(parent=i,cell=cell,dynamics=p.sim.DYN[slot//5],**difference(left,right))
                row.update(analyze(left,right,row['lift'],weights))
                yield row

if __name__=='__main__':
    rows=list(records())
    check(len(rows)==256,'incomplete mirror diagnostic')
    writer=csv.DictWriter(sys.stdout,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
