"""Receive-time and row equality audit on previously documented Go2 and Go1 records.

No new physics or robot control. A new receipt and a changed payload are different.
No inference from pressure to the calibrated ground reaction force or slip state.
"""
from pathlib import Path
from .common import check,sha,ROOT
from . import g2,go2_cdr as go
from .motion_export import write
import numpy as np
import argparse,tempfile

GO1='8977bbd6bc027341b547e55c1c7416eda1392001'
SHA={
 'GO1_matress.csv':'24a48b1ee59ea1e74f2eabaf6413f8ed1f4ed13c4909f1835296ed2fc1e87773',
 'GO1_normal_surface.csv':'a55605969d0c95067cef534504bb9eae0b19cbd7ec42637d76d9a4b5027304ff',
 'GO1_slippery_surface.csv':'7bd2ec60a7d3ced70cf19ed580403aadbf403cb57381b1bce15cce92b59bd098'
}


def changes(d):
    check(d.ndim==2 and np.isfinite(d).all(),'data matrix')
    return np.r_[True,(d[1:]!=d[:-1]).any(1)]


def channel(t,v):
    gap=np.diff(t)*1e-6
    check(len(t)==len(v) and gap.min()>=0 and t[-1]>t[0],'ordered clocks')
    delta=changes(v)
    moved=np.diff(t[delta])*1e-6
    check(len(moved)>1,'constant')
    out=dict(n=len(t),span_s=(t[-1]-t[0])*1e-9,rows_changed=int(delta[1:].sum()),
        repeat_fraction=1.-np.mean(delta[1:]),first_column_repeat=np.mean(v[1:,0]==v[:-1,0]),
        received_hz=(len(t)-1)/(1e-9*(t[-1]-t[0])),changed_hz=(delta.sum()-1)/(1e-9*(t[-1]-t[0])))
    for kind,a in [('receipt',gap),('change',moved)]:
        for q in (1,50,95,99,100):
            out[f'{kind}_gap_p{q}_ms']=np.percentile(a,q)
    return out


def reduced_go1(base):
    for name,digest in SHA.items():
        f=base/name
        check(sha(f)==digest,'Go1 at '+GO1+' / offline/data/'+name)
        x=np.genfromtxt(f,delimiter=',')
        check(x.shape[1]==7 and np.isfinite(x[:,0]).all(),'format')
        mask=np.isfinite(x[:,1:]);n=int(mask[:,0].sum())
        check(mask[:n].all()and not mask[n:].any(),'separate stream lengths')
        for label,v,s in [('pressure',x[:,:1],500),('foot_imu',x[:n,1:],250)]:
            t=np.arange(len(v),dtype='i8')*(10**9//s)
            yield dict(file=name,sha256=digest,channel=label,nominal_hz=s,**channel(t,v))


def held(t,v,clock):
    # The only sample available is one that has arrived by the current time.
    k=np.searchsorted(t,clock,side='right')-1
    check(k.min()>=0 and k.max()<len(t)and (t[k]<=clock).all(),'no future observation')
    change=changes(v)
    group=np.cumsum(change)
    last=np.maximum.accumulate(np.where(change,np.arange(len(t)),0))
    return k,group[k],(clock-t[k])*1e-6,(clock-t[last[k]])*1e-6


def experience(seq,i):
    joint,imu,press=seq
    for tag,(t,d) in zip(('joint','imu','pressure'),seq):
        yield 'channels',dict(record=i,channel=tag,**channel(t,d))
    start=max(q[0][0] for q in seq);end=min(q[0][-1]for q in seq)
    for phase in [0,500000,1000000,1500000]:
        clock=np.arange(start+phase,end,2000000,dtype='i8')
        raw=[held(t,d,clock)for t,d in seq]
        active=np.sqrt(np.mean(joint[1][raw[0][0],12:24]**2,axis=1))>.2
        sample=[np.ones(len(clock),bool),active]
        for label,mask in zip(('all','motion_proxy'),sample):
            current=np.flatnonzero(mask&(np.arange(len(clock))>=4))
            check(len(current)>120,'usable')
            cases=[]
            for name,(idx,key,age,constant_age),(_,samples) in zip(('joint','imu','pressure'),raw,seq):
                c=current
                fresh_packet=idx[c]!=idx[c-1]
                # Group IDs increase on each arrival with a change, even if a state later recurs.
                one=key[c]>key[c-1]
                two=one & (key[c-1]>key[c-2])
                spaced=(key[c]>key[c-2]) & (key[c-2]>key[c-4])
                same=(key[c]==key[c-2])
                val=samples[idx]
                adjacent=np.r_[False,np.any(val[1:]!=val[:-1],axis=1)]
                shift=np.r_[False,False,np.any(val[2:]!=val[:-2],axis=1)]
                distinct=adjacent[c]&adjacent[c-1]&shift[c]
                separated=shift[c]&shift[c-2]&np.any(val[c]!=val[c-4],axis=1)
                check(not (distinct&~two).any() and not (separated&~spaced).any(),'change indicators')
                note=dict(record=i,phase_ms=phase*1e-6,scope=label,channel=name,ticks=len(c),
                          distinct_receipt=fresh_packet.sum(),changed_once=one.sum(),changed_twice=two.sum(),
                          same_three=same.sum(),two_spaced=spaced.sum(),different=adjacent[c].sum(),
                          distinct_three=distinct.sum(),distinct_spaced=separated.sum())
                for x,val in [('receipt_age',age),('unchanged_age',constant_age)]:
                    for q in (50,95,99,100):note[f'{x}_p{q}_ms']=np.percentile(val[c],q)
                yield 'delivery',note
                cases.append((fresh_packet,one,two,same,spaced,adjacent[c],distinct,separated))
            paired=[a&b for a,b in zip(*cases[:2])]
            yield 'delivery',dict(record=i,phase_ms=phase*1e-6,scope=label,channel='joint_and_imu',ticks=len(current),
                                  **{n:a.sum()for n,a in zip(('distinct_receipt','changed_once','changed_twice',
                                                             'same_three','two_spaced','different','distinct_three','distinct_spaced'),paired)})


def analyze(go1,raw,scratch):
    check(sha(raw)==g2.CFG['sha256'],'original Go2 archive')
    write('sensing/go1.csv',reduced_go1(go1))
    rows={'channels':[],'delivery':[]}
    for i in range(1,10):
        def handle(bag):
            items=[(bag[1][0],bag[1][1][:,:24]),bag[2],bag[3]]
            for key,row in experience(items,i):rows[key].append(row)
            return {}
        go.read_trial(raw,i,scratch,handler=handle)
        print('checked',i,flush=True)
    for kind,data in rows.items():write('sensing/go2-'+kind+'.csv',data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--go1',type=Path,required=True,help='Directory containing the three source CSVs')
    p.add_argument('--go2',type=Path,default=g2.RAW)
    a=p.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT/'work')as folder:
        analyze(a.go1,a.go2,Path(folder))
