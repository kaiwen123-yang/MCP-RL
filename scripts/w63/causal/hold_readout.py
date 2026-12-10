"""No new plant or model steps. Cross-material reference accounting on archived RR events."""
import numpy as np
from w63.causal.hold_progress import progress_plan,overlap_floor
from w63.next.registry import ROOT,OUT,read,now,sha,write
from w63.next.contact import Margin,FootChart
from w63.next.contact_replay import rotation
from w63.repair.arrival import NEW,PRIOR
from w63.repair.wait import WAIT_S

def points(p,expected):
    tr=np.load(p/'trajectory.npz')['control'].astype(float)
    rr=[r for r in read(p/'b0-swings.json') if r['leg']==3 and r['time_s']>=tr[0,0]-1e-6]
    i=min(range(len(rr)),key=lambda i:abs(rr[i]['planned_touchdown_s']-expected))
    assert i>0
    def state(s):
        t=s['time_s'];ix=round((t-tr[0,0])/.002);assert abs(t-tr[ix,0])<2.e-6
        return dict(lift_s=t,body_x_m=float(tr[ix,1]),vx=float(tr[ix,20]),nominal=s['nominal'][:2],landing=s['landing'][:2]),rotation(tr[ix])
    first,_=state(rr[i-1]);target,R=state(rr[i])
    return first,target,R
def run():
    m=Margin(**read(OUT/'r1-contact.json')['calibration']['frozen'])
    sources={}
    for d in sorted(NEW.glob('next-b1-*/loaded-2')):
        p=d.parent;s=read(p/'split.json');expected=s['live_plan']['requested_s']
        means=[]
        for h in ('loaded','fresh'):
            f,t,_=points(p/(h+'-2'),expected)
            means.append(s['live_plan']['nominal_xy'][0]-t['nominal'][0])
        sources[p.name]=float(np.mean(means))
    assert len(sources)==2
    rows=[]
    for name in sources:
        other=next(x for x in sources if x!=name)
        assert other.split('-m')[-1][:6]!=name.split('-m')[-1][:6]
        p=NEW/name;s=read(p/'split.json');a=s['live_plan'];ctx=s['pre_action_public'];chart=FootChart(ctx['target'],m)
        pre=np.load(p/'common/trajectory.npz')['control'][-1].astype(float);assert pre[0]<s['fork_s']
        plan=progress_plan(a,chart,rotation(pre),ctx['v_ref'],sources[other])
        assert plan['eligible']
        for h in ('loaded','fresh'):
            early,late,R=points(p/(h+'-2'),a['requested_s'])
            q1,q2,_=points(PRIOR/name.replace('reach','timed')/(h+'-0'),a['quick_estimate_s'])
            x0=early['body_x_m']-q1['body_x_m'];x1=late['body_x_m']-q2['body_x_m']
            v1=(late['body_x_m']-early['body_x_m'])/(late['lift_s']-early['lift_s'])
            v0=(q2['body_x_m']-q1['body_x_m'])/(q2['lift_s']-q1['lift_s'])
            box=chart.candidates(late['nominal'],R)
            translated=np.asarray(late['nominal'])+[plan['extra_nominal_travel_m'],0.]
            test=chart.candidates(translated,R)
            rows.append(dict(job=name,history=h,calibration=other,calibration_split_sha256=sha(NEW/other/'split.json'),
                clock_plan=a['requested_s'],estimated_at_fork=plan,reference_only=True,
                historical_earlier_lift=early,historical_target_lift=late,prior_timed_earlier_lift=q1,prior_timed_target_lift=q2,
                wait_minus_quick_x_mm=[1000*x0,1000*x1],between_lifts_distance_lost_mm=1000*(x0-x1),
                between_lifts_mean_speed_mps=dict(wait=v1,timed_quick=v0),
                lift_delay_s=late['lift_s']-q2['lift_s'],failed_reference_overprediction_mm=1000*sources[name],
                held_out_error_after_bias_mm=1000*(sources[name]-sources[other]),
                archived_actual_nominal_reachable=bool(box and box['can_hit']),
                translated_nominal_reachable=bool(test and test['can_hit']),
                translated_tracking_min=overlap_floor(test['hit'],chart.rect,m.spatial) if test and test['can_hit'] else 0.))
    out=dict(at=now(),source_sha256=sha(ROOT/'scripts/w63/causal/hold_progress.py'),calibration=sources,records=rows,
        interpretation='One other material supplies the lag, both histories kept together. The candidate holds the diagonal for 0.5s with nonzero forward reference. Translation assumes perfect incremental tracking. It does not establish stance reach, WBC feasibility, actual RR overlap, or energy. The empirical tracking box excludes uncertainty of the body-progress forecast.',
        arithmetic='Exact 2-D piecewise-bilinear footprint minimum over the tracking box. No controller state or trajectory propagated.',
        original_reachable=sum(x['archived_actual_nominal_reachable'] for x in rows),
        nominal_translation_only=sum(x['translated_nominal_reachable'] for x in rows),
        robust_translation_only=sum(x['translated_tracking_min']>=.2 for x in rows),
        new_physics=0,extensions=0,QP=0,policy_updates=0,dispatch=False)
    write(OUT/'causal-wait.json',out)
    print('prior, kinematic, tracking',out['original_reachable'],out['nominal_translation_only'],out['robust_translation_only'])
    for x in rows:print(x['job'],x['history'],x['wait_minus_quick_x_mm'],x['between_lifts_distance_lost_mm'],x['between_lifts_mean_speed_mps'],x['estimated_at_fork']['hold_reference_mps'],x['translated_tracking_min'])
if __name__=='__main__':run()
