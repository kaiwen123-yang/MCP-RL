"""Read native P02 streams. Match the RR flight explicitly and use the actual strip width."""
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
from .resident import ROOT,read,DATA,PLAN,put
from .ladder import sha
from .storage import check
from .step_repair import native,V1,STABLE
from .onset import first_contact
from .footprints import original

def observe(folder,width):
    from w63.ab_native import overlap,runs
    r=read(folder/'result.json')
    src=original(folder.parent.name,'fresh' if 'fresh' in folder.parents[1].name else 'loaded')
    rect=np.array(read(src/'result.json')['registered_target']['rectangles'])
    logs=list(native(folder))
    t,x,f,soft=[np.concatenate(xs) for xs in zip(*logs)]
    point=x[:,3];F=f[:,3,2];half=np.sqrt(.001)/2.
    active=(point[:,0]>=.8+half)&(point[:,0]<=2.2-half)&(F>=1.)
    outside=(abs(point[:,1])>width/2-half)&active
    mismatch=(np.logical_not(soft[:,3])!=outside)&active
    row=dict(parent=folder.parent.name,id=r['id'],sha256=sha(folder/'result.json'),primary_status=r['reason'],
      returned=r['returned'],verified_preparation=r['prefix_history'],width_m=width,
      active_RR_samples=int(active.sum()),outside_RR_samples=int(outside.sum()),
      old_outside_count=r['outside_strip_loaded'],mask_disagreements=int(mismatch.sum()),
      qualified=r['passed'] and r['returned'] and r['prefix_history'] and bool(r.get('clocks',{}).get('common')))
    if not r.get('commit'):return dict(row,contact='uncommitted')
    start=r['commit']['at_s']
    next_lift=min([s['time_s'] for s in read(folder/'b0-swings.json') if s['leg']==3 and s['time_s']>start+1.e-7]+[t[-1]+.0002])
    i=first_contact(t,F,start+.10,next_lift)
    if i is None:return dict(row,contact='no_rising_edge',qualified=False)
    end=(t<next_lift)&(t>=t[i])
    overlap_fraction=overlap(point[end,:2],rect)/.001
    valid=(F[end]>=1.)&soft[end,3]&(overlap_fraction>=.20)
    held=[(a,b) for a,b in runs(valid) if b-a>=201]
    common=(t>=r['planned_s']-1.e-8)&(t<r['planned_s']+.4-1.e-8)
    time_error=1000*(t[i]-r['planned_s'])
    error_mm=1000*np.linalg.norm(point[i,:2]-r['point'])
    accepted=bool(row['qualified'] and r['commit']['legal'] and held and abs(time_error)<=30 and error_mm<=10 and common.sum()==2000)
    return dict(row,contact='measured',observed_s=float(t[i]),target_ms=float(time_error),
      swing_ms=float(1000*(t[i]-start-.20)),xy_mm=float(error_mm),sustained=bool(held),qualified=accepted,
      common_sinkage_mm=float(-1000*point[common,2].min()) if accepted else None,
      reason_if_excluded=None if accepted else 'missing_eligible_event')

def group(mode):
    folder=V1 if mode=='noise_loaded' else STABLE
    k='L5_'+mode;task=read(folder/'state.json')['tasks'][k]
    check(task['state']=='done' and sha(folder/(k+'.json'))==task['sha256'],'closed task')
    width=read(STABLE/'L5_width.json')['widened_control_m'] if mode.startswith('noiseWide') else .30
    rows=[observe(p.parent,width) for p in sorted((folder/'artifacts'/k).glob('*/attempt-*/result.json'))]
    check(len(rows)==32,'denominator')
    return dict(ok=True,passed=all(r['qualified'] for r in rows),n=len(rows),width_m=width,rows=rows,source=task['sha256'],
          prior_counts=dict(Counter(r['primary_status'] for r in rows)),eligible=sum(r['qualified'] for r in rows),
          old_outside=sum(r['old_outside_count'] for r in rows),outside=sum(r['outside_RR_samples'] for r in rows),
          mask_disagreements=sum(r['mask_disagreements'] for r in rows),
          exposure_rows=sum(r['active_RR_samples'] for r in rows),new_physics_steps=0)

def combine(name):
    groups=[read(DATA/f'L5R_{name}_{h}.json') for h in ('loaded','fresh')]
    rows=[r for g in groups for r in g['rows']]
    complete=all(r['qualified'] for r in rows) and len(rows)==64
    sd=None
    if complete:
        cells=np.asarray([r['common_sinkage_mm'] for r in rows]).reshape(8,8)
        sd=float(np.sqrt(np.mean(np.var(cells,axis=1,ddof=1))))
    return dict(ok=True,n=len(rows),valid=sum(r['qualified'] for r in rows),reached_home=sum(r['returned'] for r in rows),
        valid_histories=sum(r['verified_preparation'] for r in rows),noise_sd_mm=sd,
        passed=bool(complete and sd<=1. and name=='noise' and read(STABLE/'L5_width.json')['passed']),
        failure_penalty_mm=32.,penalty_is_measurement=False,noise_estimable=complete,
        width_m=groups[0]['width_m'],reason=None if complete else 'incomplete eligible paired strata',
        new_physics_steps=0,old_G3_unchanged=True)

if __name__=='__main__':
    print(json.dumps((combine if sys.argv[1]=='summary' else group)(sys.argv[2]),allow_nan=False))
