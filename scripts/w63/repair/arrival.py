"""Read the first three sealed 5 kHz windows, separately from the final route."""
from pathlib import Path
import numpy as np
from w63.next.registry import ROOT,OUT,J,read,sha,write,now
from w63.next.contact_replay import native
from w63.ab_native import overlap,runs
from w63.ab_target import SOLE,HALF
from w62.motion.b0 import RADIUS
from w62.material.revisit_data import soft_mask
from w63.repair.register import ADMISSION
RUNTIME=ROOT.parent/'MCP-RL-w63-repair-runtime'
NEW=RUNTIME/'work/w63/jobs'
PRIOR=ROOT.parent/'MCP-RL-w63-auto-runtime/work/w63/jobs'

def leg_commit(path,expected):
    rows=[]
    with (path/'w55-f/handover-requests.jsonl').open() as stream:
        for line in stream:
            if not line.endswith('\n'):break
            q=__import__('json').loads(line)
            if q['stage']!='request':continue
            if q['sample_time_s']>expected+.30:break
            pub=q['plan_publication'][3]
            if pub['source']=='committed_swing' and pub['valid']:rows.append(pub)
    rr=min(rows,key=lambda p:abs(p['target_time_s']-expected))
    t=rr['publication_time_s'];xx=None
    for f in sorted((path/'w55-f').glob('control-*.npz'))[:3]:
        with np.load(f) as z:
            near=np.where(abs(z['time']-t)<1e-7)[0]
            if len(near):xx=float(z['body_state_reference'][near[0],3]);break
    return dict(liftoff_s=t,scheduled_touch_s=rr['target_time_s'],scheduled_xy=rr['xy'],body_reference_x_at_liftoff=xx,event=rr['event_id'])

def contact(path,target,fork):
    t,x,f=native(path,3)
    assert t[0]==round(fork*5000)+1
    area=np.column_stack([overlap(x[:,leg,:2],target['rectangles'])/SOLE for leg in range(4)])
    loaded=(f>=1.)&soft_mask(x[:,:,:2]);fraction=area*loaded
    intervening=np.flatnonzero((fraction[:,:3]>0.).any(1))
    stop=intervening[0] if len(intervening) else len(t)
    ok=next(((i,j) for i,j in runs(fraction[:stop,3]>=.20) if j-i>=201),None)
    return dict(through_s=float(t[-1]/5000),native_samples=len(t),first_other_s=float(t[stop]/5000) if stop<len(t) else None,
        peak_loaded_overlap=float(fraction[:stop,3].max(initial=0.)),qualified=ok is not None,first_qualified_s=None if not ok else float(t[ok[0]]/5000),
        sustained_ms=None if not ok else float((ok[1]-ok[0]-1)*.2),
        first_40ms_mean_fraction=None if not ok else float(fraction[ok[0]:ok[0]+201,3].mean()),
        signal_checksums={x.name:sha(x) for pat in ['actuation-*.npz','material-*.npz'] for x in sorted(path.glob(pat))[:3]})

def collect():
    rows=[]
    for k,entry in read(ADMISSION)['authorized'].items():
        p=NEW/entry['name'];split=read(p/'split.json');plan=split['live_plan'];target=split['pre_action_public']['target']
        mode=entry['modes'][0];expected=plan['requested_s'] if mode==2 else plan['expected_load_s']
        for h in ('loaded','fresh'):
            a=h+'-'+str(mode);path=p/a
            assert read(p/(a+'-issued.json'))['split']==sha(p/'split.json')
            observed=contact(path,target,split['fork_s']);swing=leg_commit(path,expected)
            out=dict(job=entry['name'],history=h,mode=mode,requested_s=expected,recorded=swing,measured=observed,
                target_center=target['xy'],scheduled_minus_requested_ms=1000*(swing['scheduled_touch_s']-expected),
                center_gap_x_mm=1000*(target['xy'][0]-swing['scheduled_xy'][0]))
            if mode==2:
                quick=PRIOR/k.replace('rv3-value-','next-b1-timed-');old=J/k
                q=leg_commit(quick/(h+'-0'),plan['quick_estimate_s']);o=leg_commit(old/a,expected)
                out['paired_timed_quick']=q;out['original_wait']=o
                gap=min(x[0] for x in target['rectangles'])-swing['scheduled_xy'][0]-HALF
                out.update(commit_delay_vs_timed_quick_s=swing['scheduled_touch_s']-q['scheduled_touch_s'],
                    forward_recovery_from_old_wait_mm=1000*(swing['scheduled_xy'][0]-o['scheduled_xy'][0]),
                    scheduled_lag_behind_nominal_screen_mm=1000*(plan['nominal_xy'][0]-swing['scheduled_xy'][0]),
                    body_reference_lag_vs_timed_quick_mm=1000*(q['body_reference_x_at_liftoff']-swing['body_reference_x_at_liftoff']),
                    gap_from_committed_sole_to_nearest_registered_x_mm=1000*gap,
                    gap_after_even_an_extra_full_yaw_independent_shift_mm=1000*(gap-np.linalg.norm(RADIUS[:2])))
            rows.append(out)
    obj=dict(asof=now(),frozen=read(NEW/rows[0]['job']/'acquisition.json')['source_commit'],
        scope='First three sealed chunks up to absolute 9 s. A touchdown commitment is not an observed qualifying load. The extra-shift calculation is a geometric bound only, never applied. Committed endpoints are immutable. The body reference is not a measured body position.',
        original_query_steps_added=0,records=rows,wait_local=sum(r['measured']['qualified'] for r in rows if r['mode']==2),
        quick_local=sum(r['measured']['qualified'] for r in rows if r['mode']==0))
    write(OUT/'repair-first-contact.json',obj)
    for r in rows:print(r['job'],r['history'],r['measured']['first_qualified_s'],{k:round(v,3) for k,v in r.items() if type(v) in (float,np.float64) and k.endswith(('_ms','_mm','_s'))})
if __name__=='__main__':collect()
