"""Consolidate O evidence, preserving differences between recorded, complete, motion and support gates."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
from .common import read,BASE,sha,PUB,ROOT,check,verified_job
from . import o,p
from collections import Counter
from statistics import median
def emit(path,rows):
    with path.open('w')as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(x.keys()for x in rows))),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def strip(k):return {a:v for a,v in k.items() if not isinstance(v,(list,dict))}
def digest(a,z):
    check(hashlib.sha256(z['command'].tobytes()).hexdigest()==a['ctrl_hash'],'commands')
    state=z['state'];ev=z['events'];weights=z['checks'];y=z['observer'];c=z['patch']
    assert len(state)==(a['ticks']+4)//5 and len(weights)==len(ev)==len(y)==len(c)==a['ticks']
    assert abs(weights[:,5].sum(dtype='f8')-a['slip_m'])<=1e-5
    assert abs(weights[:,6].sum(dtype='f8')-a['work_J'])<.002
    lift=np.flatnonzero(ev[:,1])
    assert len(lift)==a['lift_requests']
    t=a['patch_tick'];k=a['event']
    metrics={'clock_shift_ms':int(2*(k-t)) if min(k,t)>=0 else None,
           'until_lift_ms':int(2*(a['first_unloading']-k)) if min(a['first_unloading'],k)>=0 else None,
           'time_after_patch_ms':(a['ticks']-t)*2 if t>=0 else None}
    actual=y[:,12:16];est=y[:,4:8]
    # Floating point storage at f4 can cross a threshold within 1e-5 N, so count near ties.
    threshold=.1*149.17486248
    low=0;low3=0;below=0;ties=0
    for n in lift:
        j=np.flatnonzero(ev[n,3:7]==0)
        assert len(j)==2
        F=actual[n-2:n+1,j].astype(float)
        strict=min(F.ravel())>=threshold and F[-1].sum()>=6.5*threshold
        low3+=not strict;low+=F[-1].sum()<6.5*threshold;below+=F.min()==0
        ties+=int(abs(F.min()-threshold)<.00002 or abs(F[-1].sum()-6.5*threshold)<.00002)
    check(abs(int(low3)-a['unverified_lifts'])<=ties,'lift counts')
    metrics.update(instant_zero_lifts=int(below),pair_total_low_lifts=int(low),threshold_ties=ties)
    if t>=0:
        sl=weights[t:min(t+100,len(ev)),5]
        metrics.update(sliding_first200ms_m=float(sl.sum()),exposure_200ms=len(sl)==100)
    if a['sense']:
        metrics.update(vxy_100ms=float(np.linalg.norm(y[min(50,len(y)-1),:2]-state[min(10,len(state)-1),19:21])),
                early_z_rmse_mm=float(1000*np.sqrt(np.mean((y[:250:5,3]-state[:50,2])**2))))
    if 'foot_xyz' in z.files:
        height=z['foot_xyz'][:,2::3]
        vac=(ev[::5,3:7]==0)&(ev[::5,7:11]==0)&(height<.018)&(y[::5,26:27]>=0)
        metrics['unloaded_up_foot_samples']=int(vac.sum())
        metrics['unloaded_up_trigger']=int(vac.any())
        metrics['watch_up_samples']=int(vac[:,a['watch']].sum())if a['watch']>=0 else 0
    return metrics
def collect(stages,require_receipt=True):
    recs=[];proof=[];total=0
    tasks,_=o.load()
    for k,r in tasks.items():
        which=r['args'][0]
        if which not in stages:continue
        folder,rec=verified_job(k)
        check(folder==p.OW/k,'O owner')
        check(rec['source']=='403a4d47f15aef791e6f326e4f2a9ac5e8f7f40c' and sha(folder/'data.json')==rec['digest'],'O evidence')
        if require_receipt:
            ack=read(PUB/'complete'/(k+'.json'))
            assert ack['source']==rec['source']
            proof.append(dict(key=k,report=rec['digest'],proofs=[x['id']for x in ack['assets']]))
        rows=read(folder/'data.json')['arms'];assert len(rows)==r['positions']
        for a in rows:
            extra={}
            if a.get('trajectory_sha256'):
                f=folder/(a['key']+'.npz');assert sha(f)==a['trajectory_sha256']
                with np.load(f)as z:extra=digest(a,z)
                total+=1
            row=strip(a)
            row.update(stage=which,job=k,strict_match_p=bool(a['loaded_success']and a['rmse']<=.1*a['speed']),**extra)
            recs.append(row)
    return recs,proof,total

def aggregate(recs):
    result=[]
    for k in sorted(set((a['stage'],a['speed'],a['variant']) for a in recs)):
        z=[v for v in recs if (v['stage'],v['speed'],v['variant'])==k];g=[v for v in z if not v['stop']]
        row=dict(stage=k[0],speed=k[1],variant=k[2],n=len(z),parents=len(set(x['parent']for x in z)),full=len(g),
            motion=sum(x['success']for x in z),load_verified=sum(x['loaded_success']for x in z),
            strict=sum(x['strict_match_p']for x in z),physical_fall_nonfoot=sum(x['stop']=='physical_fall/nonfoot'for x in z),
            joint_range=sum(x['stop']=='joint_range'for x in z),missed_surface=sum(x['patch_tick']<0 for x in z),
            no_next_lift=sum(x['first_unloading']<0 for x in z),first_change_before_contact=sum(x.get('clean_prefix')is False for x in z),
            lifts=sum(x['lift_requests']for x in z),unverified=sum(x['unverified_lifts']for x in z),
            ungrounded_18mm=sum(x.get('unloaded_up_trigger',0)for x in z),
            count_18mm=sum(x.get('unloaded_up_foot_samples',0)for x in z))
        for col in ('rmse','projection_Nms','slip_m','work_J','vxy_rmse','z_rmse','force_rmse'):
            row['complete_med_'+col]=median(x[col]for x in g)if g and col in g[0]else None
        for col in ('time_after_patch_ms','until_lift_ms','clock_shift_ms','sliding_first200ms_m','max_yield_m','unverified_lifts','patch_substeps'):
            a=[x[col]for x in z if x.get(col)is not None]
            row['med_'+col]=median(a) if a else None
        result.append(row)
    return result

def main():
    target=ROOT/'results/terrain_memory/p14/o-20261226'
    recs,proof,total=collect(['identity','surface','sensors'])
    assert len(recs)==1440 and total==1320
    surface=[v for v in recs if v['stage']=='surface']
    clock=[v for v in recs if v['stage']=='identity'and v['variant']=='sham']
    assert all(v['same_state'] and v['same_command'] for v in recs if v['stage']=='identity')
    target.mkdir(exist_ok=True)
    emit(target/'trials.csv',recs);emit(target/'groups.csv',aggregate(recs))
    stamp=dict(rows=len(recs),trajectories=total,matched=144,approach=8,branches=proof,
        early_motion=sum(not v['clean_prefix'] for v in surface),exposed=sum(v['patch_tick']>=0 for v in surface),
        peak_cone_excess_N=max(v['friction_excess_N']for v in surface),mu_error=max(v['mu_error'] for v in surface))
    for v in [.5,.9,1.2]:
        z=[r for r in clock if r['speed']==v]
        stamp[str(v)]=dict(window_ms=np.quantile([(r['first_unloading']-r['event'])*2 for r in z],[0,.5,1]).tolist(),
            event_minus_patch_ms=np.quantile([(r['event']-r['patch_tick'])*2 for r in z],[0,.5,1]).tolist())
    (target/'checks.json').write_text(json.dumps(stamp,indent=2)+'\n')
    print({k:v for k,v in stamp.items()if k!='branches'})
if __name__=='__main__':main()
