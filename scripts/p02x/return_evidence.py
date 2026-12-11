"""Locate actual RR return contacts in the 64 sealed wide-control noise trials."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np

from .design import PAIRS
from .field import registered_samples
from .footprints import original
from .ladder import sha
from .resident import PLAN,ROOT,read
from .step_repair import STABLE
from .storage import check

SPEC=read(PLAN/'footlog7-repair.json')

def bound(name):
    v=SPEC['sources'][name]
    d=ROOT.parent/('MCP-RL-p02x-'+v['source'][:12])/'work/p02x'
    g=read(d/'graph.json')
    check(g['sha']==v['source'] and g['hash']==v['graph'],'unbound prior graph')
    return d

def original_return(job):
    from w63.ab_native import overlap,runs
    from .onset import first_contact
    pair,history,i=job
    d=STABLE/'artifacts'/('L5_noiseWide_'+history)/pair/f'attempt-{i:03d}'
    if history=='fresh' and pair=='630803-63092' and i>=4:
        owner=bound('focus6' if i==4 else 'tail6')
        key='L5F_noiseWide_fresh' if i==4 else 'L5T_noiseWide_fresh'
        d=owner/'artifacts'/key/pair/f'attempt-{i:03d}'
    issued=d.with_suffix('.issued')
    check(read(issued)['id']==i,'different issue')
    closed=d/'result.json'
    terminal=read(closed) if closed.is_file() else {'reason':'technical_interruption','returned':False}
    ref=read(original(pair,history)/'result.json')['registered_target']
    mark=np.array(ref['xy']);rect=np.array(ref['rectangles'])
    clocks=read(PLAN/'return7-repair.json')['clocks']
    stamp=clocks[pair]['common_s']
    row=dict(parent=pair,history=history,replicate=i,issue_sha256=sha(issued),original_reason=terminal['reason'],
             returned=terminal['returned'],original_planned_s=read(issued)['planned_s'],return_clock_s=stamp,
             result_sha256=sha(closed) if closed.is_file() else None)
    packets=list(zip(sorted(d.glob('material-*.npz')),sorted(d.glob('actuation-*.npz')),strict=True))
    tail=[];unpaired=0
    for j,(mf,af) in enumerate(packets):
        # Packets are labelled by cumulative physics count. Include 1 s
        # before reversal to distinguish new force edges from existing stance.
        if int(af.stem.split('-')[-1])<81000:continue
        with np.load(mf) as m,np.load(af) as a:
            sig=a['signal'];ft,n=registered_samples(m['foot'],sig,j==len(packets)-1)
            unpaired+=n
            tail.append(np.c_[np.rint(ft[:,1].astype(float)*5000)*.0002,ft[:,15:17],sig[:,36],ft[:,5]])
    if not tail:
        check(not terminal['returned'],'missing return actuation in a completed trip')
        return dict(row,return_flights=0,closest_mm=None,matched=False)
    z=np.vstack(tail);t,xy,F,soft=z[:,0],z[:,1:3],z[:,3],z[:,4]>0
    sw=d/'b0-swings.json'
    if not sw.exists():return dict(row,return_flights=0,closest_mm=None,matched=False,unpaired_terminal=unpaired)
    lifts=[s for s in read(sw) if s['leg']==3 and s['time_s']>=17.2]
    fractions=overlap(xy,rect)
    rr=[]
    for j,s in enumerate(lifts):
        end=lifts[j+1]['time_s'] if j+1<len(lifts) else t[-1]+.0002
        i0=first_contact(t,F,.5*(s['time_s']+s['planned_touchdown_s']),end)
        if i0 is None:continue
        q=(t>=t[i0])&(t<end)
        valid=q&(F>=1.)&soft&(fractions>=.0002)
        rr.append(dict(onset_s=float(t[i0]),dx_mm=float((xy[i0,0]-mark[0])*1000),
            dy_mm=float((xy[i0,1]-mark[1])*1000),error_mm=float(1000*np.linalg.norm(xy[i0]-mark)),
            clock_ms=float(1000*(t[i0]-stamp)),held=int(max([b-a for a,b in runs(valid)],default=0))))
    closest=min(rr,key=lambda x:x['error_mm']) if rr else None
    return dict(row,return_flights=len(rr),closest_mm=closest['error_mm'] if closest else None,closest=closest,
                unpaired_terminal=unpaired,matched=bool(any(x['error_mm']<=10 and abs(x['clock_ms'])<=30 and x['held']>=201 for x in rr)))

def field():
    jobs=[(pair,h,i) for pair in PAIRS for h in ('fresh','loaded') for i in range(8)]
    with ProcessPoolExecutor(4) as procs:rows=list(procs.map(original_return,jobs,chunksize=2))
    distances=[x['closest_mm'] for x in rows if x['closest_mm'] is not None]
    return dict(ok=True,denominator=len(jobs),closed=len(rows),return_contacts=sum(x['return_flights'] for x in rows),
        rows_with_landing=len(distances),closest_mm=(min(distances) if distances else None),
        median_closest_mm=(float(np.median(distances)) if distances else None),
        retrospective_matches=sum(x['matched'] for x in rows),new_physics_steps=0,rows=rows,
        scope='Original wide field measured against the separate prospective return clock; no new noise events or G3 credit.')

def strides():
    from .observations5 import fixed_mark
    data={}
    for owner,prefix,method in [('stride7','L4Q','reobserve'),('chart7','L4X','transport')]:
        d=bound(owner)
        for h in ('fresh','loaded'):
            k=prefix+'_TM02_'+h;r=read(d/'state.json')['tasks'][k]
            check(r['state']=='done' and sha(d/(k+'.json'))==r['sha256'],'unclosed cohort')
            paths=[d/'artifacts'/k/pair/method for pair in PAIRS]
            rows=[fixed_mark(p) for p in paths]
            check(all(x['checked_pass']==x['stored_pass'] for x in rows),'native gate disagrees')
            data[k]=dict(hits=sum(x['checked_pass'] for x in rows),denominator=4,rows=rows)
    return dict(ok=True,groups=data,new_physics_steps=0)
if __name__=='__main__':
    print(json.dumps(field() if sys.argv[1]=='field' else strides(),allow_nan=False))
