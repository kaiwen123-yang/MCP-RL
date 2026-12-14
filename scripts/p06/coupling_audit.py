"""Read-only temporal audit of the archived early calls. No model calls or new physics."""
from night_native import dst,cmd
import csv,json,subprocess
with (dst/'native.csv').open(encoding='utf8')as f:
    tasks=[r for r in csv.DictReader(f) if r['success']=='1' and
           ((r['phase']=='A' and r['arm'] in ('early','early_fixed')) or
            (r['phase']=='I' and int(r['parent'])>=80 and r['arm']=='blind'))]
assert len(tasks)==34 and len(set(r['sha256']for r in tasks))==34
source=r'''
from pathlib import Path as P
import json,numpy as np,hashlib
base=P('/root/autodl-tmp')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
out=[]
for row in tasks:
    d=base/row['source']
    assert sha(d/'result.json')==row['sha256']
    r=json.loads((d/'result.json').read_bytes())
    a,b=r['window']
    assert r['success'] and r['port_verified'] and not r['hard']['bad_ticks']
    assert r['online']['profile']=='clean' and r['online']['age_max']==0
    assert r['model']['binding']['id']=='P04-dev-X5-fit-both-7661'
    assert sha(d/'signals.npz')==r['clock_sha256'] and sha(d/'impact.npz')==r['impact']['evidence']
    assert sha(d/'j6-clock.npz')==r['online']['sha']
    with np.load(d/'signals.npz')as z:y=z['raw_fz'][10*(b-a):]
    with np.load(d/'impact.npz')as z:ed=z['edits']
    with np.load(d/'j6-clock.npz')as z:prob=z['diagonal_p40']
    with np.load(d/'transfer.npz')as z:tr=z['rows']
    later=np.array(r['late_rows'])
    i,leg=map(int,np.unravel_index(y.argmax(),y.shape))
    assert abs(y[i,leg]-float(row['post_peak_N']))<1e-6 and abs((i+1)/5-float(row['post_peak_ms']))<1e-6
    # The command for tick t precedes its ten consecutive physical substeps.
    t=b+i//10
    diag=int(leg in (1,2))
    other=[0,3] if diag else [1,2]
    brakes=set(ed[:,0].astype(int));transfers=set(later[:,0].astype(int))
    current=set(ed[ed[:,0]==t,1].astype(int))
    def first(x):return (int(min(x))-b)*2 if x else None
    def next_force(x):
        hits=np.flatnonzero(x)
        return int(hits[0])/5 if len(hits) else None
    p40=float(prob[t-a,diag,0])
    rec=dict(phase=row['phase'],parent=row['parent'],card=row['card'],arm=row['arm'],route=row['route'],medium=row['medium'],
        first_brake_ms=first(brakes),first_late_transfer_ms=first(transfers),
        fourth_ms=r['clock_audit']['fourth']['confirmed_ms'],post_peak_ms=(i+1)/5,
        peak_N=float(y[i,leg]),peak_leg=r['model']['legs'][leg],peak_tick_ms=2*(t-b),
        braking_legs_at_peak='+'.join(r['model']['legs'][j]for j in sorted(current)),
        opposite_pair_braking=int(set(other)==current),diagonal_p40_at_peak=p40,
        brake_ticks=len(brakes),later_transfer_ticks=len(transfers),brake_and_later_ticks=len(brakes&transfers),
        first_cap_ms=None,first_cap_swing=None,cap_ticks=None,brake_and_cap_ticks=None,
        previous_cap_relative_ms=None,next_cap_relative_ms=None,next_cap_legs=None,sha256=row['sha256'])
    for v in (1,5,10):
        contact=y[i:,other]>v
        rec['opposite_any_'+str(v)+'N_after_ms']=next_force(contact.any(1))
        rec['opposite_both_'+str(v)+'N_after_ms']=next_force(contact.all(1))
    if row['arm']=='early':
        assert sha(d/'adaptive.npz')==r['adaptive']['evidence']
        with np.load(d/'adaptive.npz')as z:caps=z['caps'];proof=z['proof']
        cap=set(caps[:,0].astype(int))
        assert cap.issubset(transfers) and len(caps)==r['adaptive']['load_changes']
        old=max((int(v)for v in cap if v<=t),default=None)
        new=min((int(v)for v in cap if v>=t),default=None)
        if current:
            rows=proof[(proof[:,0]==t)&(proof[:,1]==2)]
            assert len(rows) and np.all(rows[:,2]==diag) and np.allclose(rows[:,7],p40)
        rec.update(first_cap_ms=first(cap),first_cap_swing=int(later[later[:,0]==min(cap),1][0]),
            cap_ticks=len(cap),brake_and_cap_ticks=len(brakes&cap),
            previous_cap_relative_ms=None if old is None else 2*(old-b)-(i+1)/5,
            next_cap_relative_ms=None if new is None else 2*(new-b)-(i+1)/5,
            next_cap_legs=None if new is None else '+'.join(r['model']['legs'][int(j)]for j in tr[tr[:,0]==new,1:3][0]))
    for k in ['previous_cap_relative_ms','next_cap_relative_ms']:
        if rec[k] is not None:rec[k]=round(rec[k],1)
    out.append(rec)
print(json.dumps(out,allow_nan=False))
'''
if __name__=='__main__':
    data=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=('tasks='+repr(tasks)+'\n'+source).encode()))
    assert len(data)==len(tasks)
    with (dst/'coupling.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader();w.writerows(data)
    for key in ('early','early_fixed','blind'):
        trials=[v for v in data if v['arm']==key]
        print(key,len(trials),sum(v['opposite_pair_braking']for v in trials),sum(v['brake_and_later_ticks']for v in trials))
