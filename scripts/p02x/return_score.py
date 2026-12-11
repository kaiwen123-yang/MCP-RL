"""Independent native score for a completed physical return, including the old scalar-write error."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .design import PAIRS
from .field import registered_samples
from .footprints import original
from .ladder import sha
from .onset import first_contact
from .resident import ROOT,PLAN,read
from .storage import check

def result_row(d):
    f=d/'result.json'
    if f.is_file():return read(f),'closed',sha(f)
    candidates=list(d.glob('result.json.*.tmp'))
    error=(d/'process.log').read_text(errors='replace')
    check(len(candidates)==1 and 'Object of type int64 is not JSON serializable' in error,'open or different interruption')
    raw=candidates[0].read_bytes()
    marker=b'"return_swing_samples": '
    check(raw.endswith(marker),'different serialization boundary')
    # Only consume complete fields preceding the unencodable measurement.
    prefix=raw[:-len(marker)].rstrip().removesuffix(b',')+b'}'
    return json.loads(prefix),'reconstructed_from_trajectory',hashlib.sha256(raw).hexdigest()

def score(d,hist,width):
    from scipy.spatial.transform import Rotation
    from w63.ab_native import overlap,runs
    m,source,sha_src=result_row(d);issue=read(d/'episode.issued')
    if not (d/'query/trajectory.npz').is_file():
        check(source=='closed' and not m['eligible'],'missing query')
        return dict(pair=d.name,source=source,native=sha_src,eligible=False,physical_event=False,returned=False,reasons=[m['reason']])
    pre=read(d/'prefix.json');ref=read(original(d.name,hist)/'result.json')['registered_target']
    mark=np.array(ref['xy']);rect=np.array(ref['rectangles']);stamp=issue['planned_s']
    check(np.array_equal(mark,issue['mark']) and np.array_equal(rect,issue['rect']) and issue['width_m']==width,'wrong mark')
    dest=d/'query';streams=[]
    packets=list(zip(sorted(dest.glob('material-*.npz')),sorted(dest.glob('actuation-*.npz')),strict=True))
    for j,(mf,af) in enumerate(packets):
        with np.load(mf) as a,np.load(af) as b:
            s=b['signal'];ft,_=registered_samples(a['foot'],s,j==len(packets)-1 and m['end_s']<30.1998)
            streams.append((np.rint(ft[:,1]*5000).astype(int),ft[:,6:18].reshape(-1,4,3),s[:,25:37].reshape(-1,4,3)[:,:,2],ft[:,2:6].astype(bool)))
    ticks,x,f,soft=[np.concatenate(v) for v in zip(*streams)]
    check(np.all(np.diff(ticks)==1),'discontinuous return')
    t=ticks*.0002;hit=m['committed'];edge=None;span=0;interference=[];outside=[]
    area=np.stack([overlap(x[:,i,:2],rect)/.001 for i in range(4)],axis=1)
    until=stamp+.4;valid_lift=False
    if hit:
        lift=hit['lift_s'];sw=read(dest/'b0-swings.json')
        rr=[e for e in sw if e['leg']==3 and abs(e['time_s']-lift)<1e-7]
        check(len(rr)==1 and hit['planned_s']==stamp and lift>17.2,'unregistered return')
        with np.load(dest/'trajectory.npz') as z:a=z['control'];state=a[np.argmin(abs(a[:,0]-lift))]
        u=Rotation.from_quat(state[[5,6,7,4]]).as_matrix()[:2,0];u/=np.linalg.norm(u)
        delta=np.array([u,[-u[1],u[0]]])@np.asarray(rr[0]['delta_m'][:2])
        valid_lift=bool(np.all(abs(delta)<=[.0220001,.0150001]) and hit['upper_mm']<=10.)
        end=min([e['time_s'] for e in sw if e['leg']==3 and e['time_s']>lift+1.e-7]+[t[-1]+.0002])
        edge=first_contact(t,f[:,3],(lift+rr[0]['planned_touchdown_s'])/2,end)
        if edge is not None:
            good=(t>=t[edge])&(t<end)&(f[:,3]>=1)&soft[:,3]&(area[:,3]>=.2)
            sections=[(a,b) for a,b in runs(good) if b-a>=201]
            span=int(max([b-a for a,b in sections],default=0))
            if sections:until=float(t[sections[0][0]+200])
    for leg in range(4):
        active=f[:,leg]>=1
        if leg==1 and hist=='loaded' and active[0]:
            released=np.flatnonzero(~active)
            active[:released[0] if len(released) else len(t)]=False
        limit=t[edge] if leg==3 and edge is not None else until
        early=np.flatnonzero(active&soft[:,leg]&(area[:,leg]>=.2)&(t<limit))
        if len(early):interference.append([leg,float(t[early[0]])])
        half=.5*np.sqrt(.001);inside=(x[:,leg,0]>=.8+half)&(x[:,leg,0]<=2.2-half)
        outside.append(int(np.sum(inside&(f[:,leg]>=1)&(abs(x[:,leg,1])>width/2-half))))
    window=int(np.sum((ticks>=round(5000*stamp))&(ticks<round(5000*stamp)+2000)))
    error_mm=float(1000*np.linalg.norm(x[edge,3,:2]-mark)) if edge is not None else None
    clock_ms=float((t[edge]-stamp)*1000) if edge is not None else None
    returned=bool(m['end_s']>=30.1998 and m['final_stable'] and m['home_error_m']<=.12 and m['progress_m']>=.70)
    event=bool(valid_lift and pre['verified'] and span>=201 and window==2000 and not interference and
        error_mm<=10 and abs(clock_ms)<=30 and pre['hard']['bad_ticks']==0 and m['hard']['bad_ticks']==0 and m['physical_event'])
    eligible=bool(event and returned and not sum(outside))
    check(eligible==m['eligible'] and event==m['physical_event'],'independent return gate disagrees')
    if source=='closed':check(span==m['return_swing_samples'] and returned==m['returned'],'native score differs')
    return dict(pair=d.name,history=hist,source=source,original_record_sha256=sha_src,issued_sha256=sha(d/'episode.issued'),
        eligible=eligible,physical_event=event,returned=returned,committed=bool(hit),clock_ms=clock_ms,xy_mm=error_mm,
        consecutive=span,common_samples=window,intervening=interference,outside_by_leg=outside,reasons=m['reasons'],
        primary_sinkage_mm=m['clocks']['common']['sinkage_mm'] if eligible else None,failed_primary_mm=None if eligible else 32.)

def group(label,hist):
    spec=read(PLAN/'seal7-repair.json');prior=spec['owner']
    owner=ROOT.parent/('MCP-RL-p02x-'+prior['source'][:12])/'work/p02x'
    k='L5U_'+label+'_'+hist;receipt=owner/(k+'.json')
    check(prior['graph']==read(owner/'graph.json')['hash'] and sha(receipt)==read(owner/'state.json')['tasks'][k]['sha256'],'unsealed run')
    rows=[score(owner/'artifacts'/k/p,hist,spec['widths'][label]) for p in PAIRS]
    return dict(ok=True,passed=all(r['eligible'] for r in rows),denominator=len(PAIRS),closed=len(rows),rows=rows,
        eligible=sum(r['eligible'] for r in rows),physical_events=sum(r['physical_event'] for r in rows),
        returned=sum(r['returned'] for r in rows),original_sha256=sha(receipt),new_physics_steps=0,
        reconstructed=sum(r['source']=='reconstructed_from_trajectory' for r in rows))
if __name__=='__main__':
    import sys
    print(json.dumps(group(*sys.argv[1:]),allow_nan=False))
