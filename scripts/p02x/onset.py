"""Re-measure RR from the committed swing, independently of the predeclared comparison window."""
import json
from pathlib import Path
import numpy as np
from .resident import ROOT,read
from .ladder import sha
from .storage import check

def first_contact(t,normal,apex,next_lift):
    edges=(normal[1:]>=1.)&(normal[:-1]<1.)
    candidates=np.flatnonzero(edges&(t[1:]>=apex-1.e-8)&(t[1:]<next_lift-1.e-8))
    return int(candidates[0]+1) if len(candidates) else None

def one(path):
    import hashlib
    r=read(path/'result.json')
    swing=r['commit']
    row=dict(id=path.parent.name+'/'+path.name,target=r['target'],cycle=r['cycle'],offset_mm=r['offset_mm'],
             original_status=r['reason'],source_sha256=sha(path/'result.json'),registered_s=r['planned_s'])
    if not swing:return dict(row,disposition='uncommitted')
    start=swing['at_s'];events=read(path/'b0-swings.json')
    flights=sorted([e for e in events if e['leg']==3 and e['time_s']>=start-1.e-7],key=lambda e:e['time_s'])
    check(abs(flights[0]['time_s']-start)<1.e-7,'wrong swing')
    last=flights[1]['time_s'] if len(flights)>1 else r['end_s']
    data=[];ids=[]
    for f in sorted(path.glob('actuation-*.npz')):
        end=int(f.stem.split('-')[-1])/5000
        if end<start or end>last+1.01:continue
        with np.load(f) as a:x=a['signal'][:,[0,36]]
        data.append(x);ids.append(sha(f))
    trace=np.vstack(data);clock=np.rint(trace[:,0].astype(float)*5000).astype(int)
    check(np.all(np.diff(clock)==1),'measurement gap')
    i=first_contact(clock*.0002,trace[:,1],start+.10,last)
    row.update(issued_liftoff_s=start,registered_legal=swing['legal'],first_window_s=r['clocks']['first_force_s'],
               input_hashes=ids)
    if i is None:return dict(row,disposition='no_observed_rising_edge')
    hit=float(clock[i])*.0002
    return dict(row,disposition='observed',onset_s=hit,signed_error_ms=(hit-r['planned_s'])*1000,
                relative_to_swing_end_ms=(hit-flights[0]['planned_touchdown_s'])*1000,
                outside_left_boundary=hit<r['planned_s']-.060-1.e-7)

def scan(folder):
    recorded=[one(p.parent) for p in sorted(folder.glob('*/attempt-*/result.json'))]
    valid=[r for r in recorded if r['disposition']=='observed']
    clock=[abs(r['signed_error_ms']) for r in valid]
    delta=[abs(r['relative_to_swing_end_ms']) for r in valid]
    return dict(scope='post-hoc onset measurement with a fixed event identity; no change to the original gate',
        rows=recorded,completed=len(recorded),committed=sum(x['disposition']!='uncommitted' for x in recorded),
        observed=len(valid),earlier_than_window=sum(r['outside_left_boundary'] for r in valid),
        absolute_time_p95_ms=float(np.percentile(clock,95)) if clock else None,
        from_swing_end_p95_ms=float(np.percentile(delta,95)) if delta else None,new_physics_steps=0)
if __name__=='__main__':
    from .follow import V1
    from .resident import DATA,put
    for k in ('L4_rigid_loaded','L5_noise_loaded'):
        report=scan(V1/'artifacts'/k)
        put(DATA/(k+'-onsets.json'),report)
        print(json.dumps({key:value for key,value in report.items() if key!='rows'}))
