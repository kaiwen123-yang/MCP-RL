"""A finite-record comparison bound for the K5 base-velocity correction.
Run as a separate offline audit. No scoring truth enters the update or the bound.
"""
from .common import BASE, ROOT, check, read, sha
from .motion_export import write
from . import k5_replay as k, k5, k6
import tempfile, hashlib
import numpy as np

H=.002
G=.045
CAP=.14
SCALE=.10
KNEE=.90
THRESHOLDS=(1.,2.,5.)


def update(y):
    """Independently reconstruct the true kinematic availability and the clamped velocity update."""
    n=len(y)
    model,_=k.m_speed.plant()
    bw=model.body_subtreemass[1]*9.81
    check(k.OPT[0]==G and y.shape==(n,48),'runtime')
    z=y[:,11:23].reshape(n,4,3)
    raw=np.clip(y[:,35:47].reshape(n,4,3)[:,:,2],0.,3.*bw)
    raw[0]=np.array([.5,0,0,.5])*bw
    standing=raw>.1*bw
    valid=np.zeros_like(standing)
    valid[2:]=standing[2:]&standing[1:-1]&standing[:-2]
    weight=valid*np.minimum(1.,raw/(.4*bw))
    pred=y[:-1,:3]+H*y[1:,8:11]
    difference=pred[:,None,:]-z[1:]
    xy2=(difference[:,:,:2]**2).sum(2)
    gate=weight[1:]/(1.+(xy2/.12**2)**2+(difference[:,:,2]/SCALE)**4)
    norm=gate.sum(1)
    available=np.minimum(1.,norm/KNEE)
    target=(gate[:,:,None]*z[1:]).sum(1)/np.maximum(norm[:,None],1.e-12)
    increment=G*available[:,None]*np.clip(target-pred,-CAP,CAP)
    increment[norm<=1.e-12]=0.
    error=float(np.max(abs(y[1:,:3]-(pred+increment))))
    availability=float(np.max(abs(available-y[1:,7])))
    check(error<1.e-10 and availability<1.e-10,'posterior recurrence')
    return z[:,:,2],weight,error,availability


def lower(v0,delta,target,w=None):
    """Scalar comparison, for either sign, using the upper bound on support influence."""
    n=len(delta)
    check(target.shape==(n,4)and (w is None or w.shape==target.shape),'record')
    out=np.empty(n+1);out[0]=v0
    for i,(inc,obs) in enumerate(zip(delta,target)):
        before=out[i]+inc
        mass=0.
        for j,leg in enumerate(obs):
            c=1. if w is None else w[i,j]
            if c==0.:continue
            u=max(0.,before-leg)/SCALE
            mass+=c/(1.+(u*u)**2)
        out[i+1]=before-G*CAP*min(1.,mass/KNEE)
    return out


def recoverability(y,i):
    z,w,error,availability=update(y)
    increments=y[1:,10]*H
    rows=[];witness=[]
    for cutoff in THRESHOLDS:
        indices=np.flatnonzero(np.abs(y[:,2])>cutoff)
        for label,coeff in [('all_four',None),('load_and_dwell',w)]:
            row=dict(trial=i,branch=label,threshold_mps=cutoff,observed=len(indices)>0,
                     recurrence_error=error,availability_error=availability)
            rows.append(row)
            if not len(indices):continue
            j=int(indices[0]);sign=float(np.sign(y[j,2]));actual=sign*y[j:,2]
            target=sign*z[j+1:]
            envelope=lower(actual[0],sign*increments[j:],target,None if coeff is None else coeff[j+1:])
            slack=float((actual-envelope).min())
            check(slack>=-1.e-8 and np.isfinite(envelope).all(),'envelope')
            level=float(envelope.min())
            row.update(start_tick=j,start_s=H*j,sign=sign,anchor_mps=float(actual[0]),n_tail=len(actual),
                       actual_min=float(actual.min()),actual_end=float(actual[-1]),lower_min=level,
                       lower_end=float(envelope[-1]),slack_min=slack,stays_outside_half=level>.5+1.e-8,
                       limit_without_correction=float(actual[0]+sign*increments[j:].sum()))
            if cutoff==1. and label=='load_and_dwell':
                for start in range(0,len(actual),250):
                    end=min(len(actual),start+250)
                    a=actual[start:end];b=envelope[start:end]
                    witness.append(dict(trial=i,sign=sign,begin_s=(j+start)*H,last_s=(j+end-1)*H,points=len(a),
                       estimate_min=float(a.min()),estimate_end=float(a[-1]),lower_min=float(b.min()),lower_end=float(b[-1])))
    return rows,witness


def data(bag,i):
    clock,x,*_=k.sample(bag[1:])
    y=k.estimate(x,2)
    rows,witness=recoverability(y,i)
    return dict(sensor_digest=hashlib.sha256(x.tobytes()).hexdigest(),n=len(x),rows=rows,
                witness=witness,end=y[-1,:3].tolist(),mean_accel=float(y[1:,10].mean()),
                fraction_on=float(np.mean(y[:,7]>.05)))


def external(i):
    if i!=k6.ID:return k6.prior(i)
    from .motion_export import SOURCES
    path=BASE/('MCP-RL-p04-'+SOURCES['k6'][:12])/'work/p04'
    key=k6.REPAIR
    receipt=read(path/k6.LABEL/'accepted'/(key+'.json'))
    check(receipt['source']==SOURCES['k6'] and receipt['result']==sha(path/key/'result.json') and receipt['lease']==sha(k6.POOL/(key+'.json')),
          'repair acceptance')
    return k6.j2.signed(path,receipt['source'],key)


def audit():
    binding=k5.binding()
    v=read(k6.UP/k5.LABEL/'boundary.json')
    check(all(v[q]==x for q,x in binding.items()),'same code and recordings')
    parts=[];series=[]
    for i in k5.IDS:
        ref=external(i)
        with tempfile.TemporaryDirectory(dir=ROOT/'work')as d:
            obj=k.go.read_trial(k.g2.RAW,i,d,handler=lambda bag:data(bag,i))
        q=next(u for u in ref['sensors']if u['phase_ns']==0 and u['method']=='balance'and u['case']=='as_recorded')
        x=next(u for u in ref['timing']if u['phase_ns']==0)
        check(q['n']==obj['n'] and obj['sensor_digest']==x['sensor_digest'] and
              ref['crc32']==obj['crc32'] and obj['end']==q['terminal_v'] and
              obj['fraction_on']==q['kinematic_active']and obj['mean_accel']==q['accel_z_mean'],'record')
        for row in obj['rows']:
            row.update(recording_crc=obj['crc32'],sensor_sha256=x['sensor_digest'],scope=ref['role'],
                       recording_ticks=q['n'],gait=ref['gait'],terrain=ref['terrain'])
            if row['threshold_mps']==1.:
                check(row.get('start_s')==q['first_abs_vz_above_1_s'],'first passage')
        parts+=obj['rows'];series+=obj['witness']
        print(i,parts[-6].get('start_s'),parts[-6].get('lower_min'),parts[-6].get('lower_end'),flush=True)
    write('k6/basin.csv',parts)
    write('k6/basin-trace.csv',series)


if __name__=='__main__':audit()
