"""Full-rate audit on archived movement paths. Static alternative screening, never a physical rollout."""
from .common import *
from . import d4,w2,w3,e4_data as data,e5,motion_export as out,motion_stats as stats
import numpy as np
from collections import defaultdict

BW=149.17486248


def describe(F,t,diag,valid):
    st=F[t[:,None]-np.array([2,1,0])]
    side=np.take_along_axis(st,np.c_[diag,3-diag][:,None,:],axis=2)
    criterion=(side.min((1,2))>=BW*.1)&(side[:,-1].sum(1)>=BW*.65)
    return dict(accepted=int(criterion.sum()),caught=int(np.sum(~criterion&~valid)),
           held=int(np.sum(~criterion&valid)),missed=int(np.sum(criterion&~valid)))


def compute(case,x,force,times,legs,valid,models):
    p=np.mean([data.predict(x,m)for m in models],axis=0,dtype=np.float64)
    check(np.isfinite(p).all(),'network data')
    raw=x[:,4:8].astype(float);imu=x[:,9:13].astype(float);guard=x[:,13:17].astype(float)
    F=np.maximum(0.,raw+20.*p[:,:4])
    s=np.abs(p[:,:4]*20.)>30.
    mask=(np.arange(len(x))%5)==0
    idx=times[:,None]-np.array([2,1,0])
    event=np.zeros_like(force,dtype=bool)
    event[idx[:,:,None],np.c_[legs,3-legs][:,None,:]]=True
    base=dict(case,positions=len(x),releases=len(times),bad=int(sum(~valid)),
              clipped=int(s.sum()),within_release=int((event&s).sum()),event_legs=int(event.sum()))
    proba=1./(1.+np.exp(-np.clip(p[times,12+legs],-40.,40.)))
    allow=proba>=.90
    base.update(probability_held=int(np.sum(~allow&valid)),probability_caught=int(np.sum(~allow&~valid)),
                probability_brier=float(np.sum((proba-valid.astype(float))**2)))
    rows=[]
    for name,v in [('raw',raw),('imu',imu),('guard',guard),('limit30',np.maximum(0.,raw+np.clip(20.*p[:,:4],-30.,30.))),
                   ('estimate',F)]:
        err=(v-force)**2
        frac=float(err[s].sum()/max(err.sum(),1.e-12))
        a=describe(v,times,legs,valid)
        rows.append(dict(base,method=name,rmse=float(np.mean(err)**.5),anchor_rmse=float(np.mean(err[mask])**.5),
                         interleaved_rmse=float(np.mean(err[~mask])**.5),event_rmse=float(np.mean(err[event])**.5) if event.any()else None,
                         clipping_region_sse=frac,**a))
    return rows


def records(lane,i,k,models,subset=None,engineering=False):
    a=d4.signed(lane,k);path=d4.path(lane)/k
    rows=[]
    for r in a['rows']:
        if subset and r['variant'] not in subset:continue
        if engineering and r['key']!='t4w_period':continue
        ref=w2.commands(a['assigned'] if lane=='W2' else r['scenario'],r['configured_n'])
        f=path/(r['key']+'.npz')
        check(sha(f)==r['trajectory_sha256'],'path')
        with np.load(f)as z:
            force=z['loads'].astype(float);idx=np.arange(len(force));Q=z['lifts'];t=Q[:,0].astype(int)
            check(np.array_equal(ref[::5],z['ref']),'command reference')
            x=data.feature(z['estimate'],z['correction'],ref[idx,0],idx)
            legs=Q[:,1].astype(int);valid=Q[:,7].astype(bool)
            check(len(t)==r['lift_requests']and t.min(initial=3)>=2,'lifts')
            audit=describe(force,t,legs,valid)
            check(audit['missed']==audit['held']==0,'stored threshold')
            src=dict(lane=lane,parent=i,key=r['key'],job=k,condition=r.get('clock','clean'),
                     variant=r['variant'],speed=r['speed'],profile=r.get('profile',r.get('setting')))
            rows.extend(compute(src,x,force,t,legs,valid,models))
    return rows


def save(name,rows):
    blocks=[]
    for k in sorted({r['variant']for r in rows}):
        for g in sorted({r['method']for r in rows}):
            sample=[r for r in rows if r['variant']==k and r['method']==g]
            val=dict(variant=k,method=g,paths=len(sample),parents=len({r['parent']for r in sample}))
            for key in ('releases','positions','bad','clipped','within_release','event_legs','accepted','caught','held','missed','probability_held','probability_caught','probability_brier'):
                val[key]=sum(r[key]for r in sample)
            for key in ('rmse','anchor_rmse','interleaved_rmse','event_rmse','clipping_region_sse'):
                a=[r[key]for r in sample if r[key]is not None]
                val[key]=float(np.mean(a))if a else None
            print(name,k,g,val['positions'],val['clipped'],val['bad'],val['caught'],val['held'],
                  round(val['rmse'],4),round(val['event_rmse'],4),flush=True)
            blocks.append(val)
    out.write('e4/dense-'+name+'.csv',rows)
    out.write('e4/dense-'+name+'-means.csv',blocks)
    pairs=[]
    for arm in sorted({r['variant']for r in rows}):
        t=[a for a in rows if a['variant']==arm]
        for method,base in [('estimate','limit30'),('estimate','imu'),('limit30','imu'),('estimate','raw')]:
            for endpoint in ('rmse','event_rmse','held','missed'):
                a=stats.paired(t,['key'],{method:1,base:-1},endpoint,arm,method,base,choice='method',force_full=True)
                if a:pairs.append(a)
    out.write('e4/dense-'+name+'-paired.csv',pairs)


def main(lane):
    _,models,freeze=e5.prior()
    check(freeze==read(out.OUT/'e4/ensemble-source.json'),'E5 frozen transfer')
    rows=[]
    if lane=='w3':
        for i in w3.TEST:
            rows.extend(records('W3',i,w3.job(i),models,['archive','no_veto']))
        check(len(rows)==384*2*5,'W3 control sample')
    elif lane=='w2':
        for i in w2.IDS:
            for g in range(2):rows.extend(records('W2',i,w2.job(i,g),models))
        check(len(rows)==1536*3*5,'W2 panel')
    else:raise ValueError('panel')
    save(lane,rows)


if __name__=='__main__':
    for lane in sys.argv[1:]:main(lane)
