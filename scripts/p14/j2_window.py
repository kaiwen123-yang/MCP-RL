"""Where the next leg-exchange opportunity disappears in the restricted-sensor tree.
All counterfactual eligibility traces are offline diagnostics on the realized path.
"""
from .common import *
from . import j2,b2
from .report_round import DEST,save_csv,write,difference
import numpy as np
from collections import Counter
def scan(root,v):
    t=v['event'];c=v['swing_tick']
    fn=root/(v['key']+'.npz')
    check(sha(fn)==v['trajectory_sha256'],'J2 record')
    row=dict(parent=v['parent'],field=v['field'],pre=v['pre'],post=v['post'],key=v['key'],stop=v['stop']or'',
             qualified=v['qualified'],motion=v['success'],event=t,arrived=v['slot'],next=c>=0,slot=c,
             peak_sink_mm=v['max_yield_m']*1000,hit=v['patch_tick']>=0,lag=v['first_contact_delta_ms'])
    if t<0:return row
    with np.load(fn)as q:
        force=q['loads'].astype(float)
        e=q['history'];angles=q['state']
        f=v['watch'];ids=np.array([f,3-f])
        h=force[:,ids]
        # Beginning at the commit opportunity. A lift on the same tick cannot be changed later.
        begin=v['decision'];end=c+1 if c>=0 else len(force)
        if begin<2 or not v['slot'] or end<=begin:return row
        time=np.arange(begin,end)
        pair=h.sum(1)>=(.65*149.17486248)
        leg=h.min(1)>=(.10*149.17486248)
        actual=pair[time]&leg[time]&leg[time-1]&leg[time-2]
        allowed,prev,planned,ready,due=(e[time,6:11]>.5).T
        p=planned&ready&due
        can=actual&p
        guard=prev&p
        release=guard&allowed
        check(np.count_nonzero(release)==int(c>=0),'release accounting')
        sample=np.arange((begin+4)//5,(end+4)//5)
        loaded=np.flatnonzero(leg[time]&pair[time])
        at=np.flatnonzero(actual)
        earliest=np.flatnonzero(can)
        def onset(x):return int(x[0])*2 if len(x) else None
        reason=('exchanged'if c>=0 else 'no_actual3'if not actual.any()else 'no_joint_plan'if not can.any()
                else 'estimator' if not (can&prev).any()else 'veto')
        row.update(trigger=reason,window_ms=len(time)*2,actual3=int(actual.sum()),both_now=len(loaded),
            planned=int(planned.sum()),ready=int(ready.sum()),aligned_plan=int(p.sum()),actual_and_plan=int(can.sum()),
            estimated_and_plan=int(guard.sum()),neural_permit=int(allowed.sum()),veto_count=int((guard&~allowed).sum()),
            covered_without_veto=int((can&prev).sum()),first_observed_ms=onset(loaded),first_3_ms=onset(at),first_feasible_ms=onset(earliest),
            deepest_front_extension=(float(np.max(angles[sample][:,[9,12]]))if len(sample)else None),
            actual_on_commit=bool(actual[-1])if c>=0 else None,instant_peak_N=float(np.max(h[time].sum(1))))
    return row
def summary(rows):
    results={}
    for name,sel in [('all',rows),('no_yield',[a for a in rows if a['field']<2]),('yield',[a for a in rows if a['field']>=2])]:
        results[name]=dict(n=len(sel),strict=sum(v['qualified']for v in sel),next=sum(v['next']for v in sel),
          missing=Counter(v.get('trigger','no_slot')for v in sel if not v['next']),
          joint_later=sum(v['next'] and v['stop']=='joint_range'for v in sel),
          realized_support_and_plan=sum(not v['next']and v.get('actual_and_plan',0)>0 for v in sel),
          veto_only=sum(not v['next']and v.get('veto_count',0)>0 for v in sel),
          temporary_low=sum(v.get('both_now',0)>0 and not v.get('actual3',0) for v in sel))
    return results
def run(save=False):
    rows=[];pairs=[];entries=[]
    for i in j2.IDS:
        key=j2.job(i)
        if not (b2.JW/key/'result.json').is_file():continue
        d,r=verified_job(key);check(d==b2.JW/key and r['source']==b2.CFG['J2']and r['digest']==sha(d/'data.json'),'owner')
        rec=read(d/'data.json')
        entries.append(i)
        if not rec.get('entered'):continue
        pairs.extend(rec['pairs'])
        for v in rec['rows']:
            if v['swing']==0 and (save or v['pre']==v['post']==0):rows.append(scan(d,v))
    base=[a for a in rows if a['pre']==a['post']==0]
    stats=summary(base);print('parents',len(entries),stats)
    if save:
        check(len(entries)==len(j2.IDS),'J2 complete')
        out=DEST/'j2';out.mkdir(exist_ok=True)
        save_csv(out/'opportunities.csv',rows);save_csv(out/'first_command.csv',pairs)
        write(out/'window.json',dict(default=stats,per_control={str((a,b)):summary([v for v in rows if (v['pre'],v['post'])==(a,b)])
                 for a,b in np.ndindex(3,3)}))
if __name__=='__main__':run('--save'in sys.argv)
