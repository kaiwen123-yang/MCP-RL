"""Old handover traces, actual blocker and a causal delayed-target feasibility screen."""
import numpy as np
from w63.next.registry import ROOT,OUT,J,read,sha,now
from w62.motion.world import save as write
from w63.next.contact_replay import rotation
from w63.next.contact import Margin,FootChart,TRANSFER,TARGET,WAIT,QUICK,SOLE,translate,project,overlap
from w63.next.target_timing import basis
from w63.ef_joint import target_candidate
from w63.repair.wait import wait_plan,WAIT_S,DT,V,advance,DELAY_RANGE
from pathlib import Path

def direct_check(p,q,s,m,plan):
    c=np.load(q/'trajectory.npz')['control'];target=s['pre_action_public']['target'];chart=FootChart(target,m)
    rr=[a for a in read(q/'b0-swings.json') if a['leg']==TARGET and s['fork_s']<=a['time_s']<s['fork_s']+3.]
    result=read(q/'result.json');issue=next(e for e in result['events'] if e['event']=='option_issued')
    commit=next(e for e in result['events'] if e['event']=='support_commit')
    assert issue['option']==WAIT and commit['b0_mode']==1 and TARGET in commit['pair']
    early=commit['t']-issue['t'];t0=commit['t'];v0=s['pre_action_public']['v_ref'][0]
    k=round(early/DT);v=v0;loss=0.
    # The old issue set the 0.045 m/s limit before the actual transfer.
    for _ in range(k):
        v+=max(-.001,min(.001,issue['route_speed_m_s']-v));loss+=(v0-v)*DT
    coast=advance(v0,.5,0.,.5)[1]-advance(v,.5,0.,.5)[1]
    clock=plan['requested_s']
    near=min(rr,key=lambda a:abs(a['planned_touchdown_s']+m.delay_s-clock))
    nominal=np.array(near['nominal'][:2]);estimated=near['planned_touchdown_s']+m.delay_s
    raw=nominal+np.array([loss+coast,0])
    ix=round((near['time_s']-s['fork_s'])/DT);R=rotation(c[ix])
    old=chart.candidates(nominal,R);changed=chart.candidates(raw,R)
    return dict(history=q.name,early_speed_issue_s=issue['t'],legal_hold_s=t0,lead_s=early,old_estimated_speed_at_commit=v,
        before_commit_reference_loss_m=loss,additional_coast_loss_m=coast,combined_reference_loss_m=loss+coast,
        old_nearest_lift_s=near['time_s'],old_nominal_xy=nominal.tolist(),old_fore_aft_shortfall_m=float(target['xy'][0]-nominal[0]),
        old_same_site_available=bool(old and old['can_hit']),shift_only_available=bool(changed and changed['can_hit']),
        old_landing_time_estimate_s=estimated,original_hit=bool(result['history']['sustained']),
        actual_legal_pair=commit['pair'],previously_reachable_clock=abs(commit['t']-plan['selected']['commit_s'])<=m.tolerance_s,
        recorded_wait_sha256=sha(q/'result.json'))

def check():
    original=read(OUT/'r1-contact.json');m=Margin(**original['calibration']['frozen'])
    reg=read(OUT/'r6-registration.json');cal=read(OUT/'b1-timing-admission.json')['calibration']
    parents=[q['parent'] for q in reg['B1']['assignments'] if q['option']=='wait']
    rows={};geometry=0
    for k in original['parents']:
        folder=J/k;sp=read(folder/'split.json')
        if not (folder/'loaded-2/result.json').is_file():continue
        assert sha(folder/'split.json')==original['parents'][k]['split_sha256']
        pub=original['parents'][k]['prior_forecast'];ctx=sp['pre_action_public']
        pre=np.load(folder/'common/trajectory.npz')['control'][-1].astype(float)
        assert pre[0]<sp['fork_s'] and pub['publication_time_s']<=sp['fork_s']
        R=rotation(pre);t=sp['fork_s'];target=ctx['target']
        plan=wait_plan(target,m,t,pub,ctx['v_ref'],R,sp['registered_fork_s']+11,cal['signed_median_body_m'])
        if 'requested_s' not in plan:raise ValueError(k)
        # Compare the actual planner ABI to the same B0 projection using the public nominal.
        mask=(True,True,True,True);nominal=np.r_[plan['nominal_xy'],.022]
        for leg in range(4):
            for action in [WAIT,QUICK]:
                for cmd_mask,locked,addr in [(mask,False,target),((False,)*4,False,target),(mask,True,target),(mask,False,None)]:
                    point=target_candidate(action,.50,[0.,0.],cmd_mask,addr,leg,nominal,R,committed=locked)
                    cmd=translate(action,.50,[0.,0.],cmd_mask,target=addr,committed=locked)
                    if cmd is None or action==WAIT:assert point is None
                    else:
                        guide=addr['xy'] if leg==TARGET and addr is not None else None
                        assert np.max(np.abs(point-project(leg,nominal,R,cmd[1],guide)[0]))<1e-12
                    geometry+=1
        records=[direct_check(folder,folder/(h+'-2'),sp,m,plan) for h in ['loaded','fresh']]
        row=dict(causal=plan,legacy=records,registered=k in parents,split_sha256=sha(folder/'split.json'))
        if k in parents:
            pair=ROOT.parent/'MCP-RL-w63-auto-runtime/work/w63/jobs'/k.replace('rv3-value-','next-b1-timed-')
            prior=read(pair/'receipt.json')
            assert prior['status']=='pair_verified' and prior['source_sha256']==sp['parent_support_sha256']
            witness=[]
            for rec in prior['branches']:
                at=rec['sustained_onset_s'];commit=rec['prior_transfer']['t']
                witness.append(dict(history=rec['history'],old_quick_onset_s=at,actual_quick_commit_s=commit,
                    matches_commit=abs(commit-plan['selected']['commit_s'])<=m.tolerance_s,
                    projected_delay_band_s=[plan['requested_s']-m.tolerance_s-at,plan['requested_s']+m.tolerance_s-at],
                    delay_band_legal=bool(plan['requested_s']-m.tolerance_s-at>=DELAY_RANGE[0] and plan['requested_s']+m.tolerance_s-at<=DELAY_RANGE[1])))
            row.update(paired_quick_sha256=sha(pair/'receipt.json'),reference=witness,eligible_R1=bool(
                plan['available'] and all(z['matches_commit'] and z['delay_band_legal'] for z in witness)
                and all(z['previously_reachable_clock'] and not z['original_hit'] for z in records)))
        rows[k]=row
    out=dict(schema='W63-same-address-wait-1',at=now(),wait_sha256=sha(Path(__file__).with_name('wait.py')),
        paired_quick_source='2382c9b4ddb93426fb54451b183c1a11d13a2d3e',targets=parents,rows=rows,projection_checks=geometry,
        method='Use causal FR release, the already published RR step, measured B tracking and 500 Hz acceleration limits. Track speed until the first legal RR hold, hold 0.50 s, resume with the same 90 ms prior transfer as the timed quick control.',
        timing='Require requested onset ±83.8 ms AND measured extra delay 0.30–0.70 s versus the original paired timed quick. First uninterrupted RR load spans 201 native points, Fz>=1 N, registered FR overlap >=20%, no earlier intervening load.',
        limitation='Reconstructed reference differences and empirical corner screens do not prove dynamic feasibility. No future measured position is used by the live controller. Separate R2 witness required.',
        new_queries=0,model_extensions=0,QP=0,training_updates=0)
    write(OUT/'repair-wait-screen.json',out)
    for k in parents:
        r=rows[k];print(k,r['eligible_R1'],r['causal']['requested_s'],r['causal']['min_tracking_corner_fraction'],r['legacy'][0],flush=True)
if __name__=='__main__':check()
