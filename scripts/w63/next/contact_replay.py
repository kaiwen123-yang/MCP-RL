"""R1 action-path replay. No new material, model or robot integration."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from w63.ab_native import overlap, runs
from w63.next.contact import (DETOUR, WAIT, QUICK, TARGET, PROTECT, RADIUS, OFFSETS, SOLE,
    FootChart, Margin, Intent, TargetOptions, TargetControl, plan_delay, project,
    translate, clearance, soft_mask, resolved_offset)

ROOT=Path(__file__).resolve().parents[3]
NATIVE=ROOT/'docs/research/20261210-s1-native'
MS=.0002


def read(p):
    return json.loads(p.read_bytes())


def requests(folder):
    src=folder/'w55-f/handover-requests.jsonl'
    return [z for z in map(json.loads,src.read_bytes().splitlines()) if z['stage']=='request']


def native(folder, n):
    feet=[]; forces=[]
    for f,a in zip(sorted(folder.glob('material-*.npz'))[:n],sorted(folder.glob('actuation-*.npz'))[:n],strict=True):
        with np.load(f) as m,np.load(a) as u:
            foot=m['foot']
            act=u['signal']
        if not np.array_equal(np.rint(foot[:,1]/MS).astype(int),np.rint(act[:,0].astype(float)/MS).astype(int)):
            raise ValueError('Native force and position clock mismatch')
        feet.append(foot[:,[1,*range(6,18)]])
        forces.append(act[:,27:37:3])
    f=np.concatenate(feet)
    t=np.rint(f[:,0]/MS).astype(int)
    if not np.all(np.diff(t)==1):
        raise ValueError('Native data gap')
    return t,f[:,1:].reshape(-1,4,3),np.concatenate(forces)


def calibrate(jobs):
    """B, fixed A0C0 only. No RV3-A trajectory is visible to this function."""
    tracking=[]; localization=[]; delay=[]; period=[]; lag=[]; ids=[]
    for p in sorted(jobs.glob('p2-ac-m*-B/A0C0')):
        ids.append(p.parent.name+'/A0C0')
        t,xyz,force=native(p,5)
        c=np.load(p/'trajectory.npz')['control'].astype(float)
        t0=read(p/'result.json')['query_start_s']
        # Geometry at the control boundary vs the next 0.2 ms pre-step observation.
        fr=np.rint(c[:,0]/MS).astype(int)+1-t[0]
        take=np.flatnonzero((fr>=0)&(fr<len(t)))
        loaded=take[force[fr[take],1]>=1.]
        localization.extend(np.max(abs(c[loaded,65:67]-xyz[fr[loaded],1,:2]),axis=1).tolist())
        rr=[z for z in read(p/'b0-swings.json') if z['leg']==3 and t0<=z['time_s']]
        req=requests(p)
        for j,s in enumerate(rr[:-1]):
            end=s['planned_touchdown_s']
            stop=rr[j+1]['time_s']
            if round(stop/MS)>t[-1]:
                break
            ix=np.flatnonzero((t*MS>=end-.10)&(t<round(stop/MS))&(force[:,3]>=1.))
            if not len(ix):
                continue
            tracking.append(float(np.max(abs(xyz[ix,3,:2]-s['landing'][:2]))))
            delay.append(t[ix[0]]*MS-end)
            if j:
                period.append(s['time_s']-rr[j-1]['time_s'])
            published=[x['plan_publication'][3] for x in req if x['sample_time_s']<s['time_s']-1.e-8
                       and x['plan_publication'][3]['source']=='forecast_pair']
            if published:
                lag.append(end-published[-1]['target_time_s'])
    center=float(np.median(delay))
    lag0=float(np.median(lag))
    # Sum separate empirical upper deviations, plus one 500 Hz issue interval.
    tol=float(np.max(np.abs(np.asarray(delay)-center))+np.max(np.abs(np.asarray(lag)-lag0))+.002)
    m=Margin(max(tracking),max(localization),center,tol,float(np.median(period)),lag0)
    return m,dict(sources=ids,measurements={k:dict(n=len(v),p0_p50_p95_max=np.percentile(v,[0,50,95,100]).tolist())
        for k,v in dict(loaded_tracking_linf_m=tracking,simulated_FR_localization_linf_m=localization,
                        native_first_load_minus_planned_s=delay,RR_period_s=period,
                        lift_plan_minus_prior_handover_forecast_s=lag).items()},
        frozen=asdict(m),spatial_margin_m=m.spatial,
        scope='First five native chunks per B/A0C0. Max loaded RR tracking error and max paired FR control/native XY discrepancy. The latter is simulation clock/precision only. No real localization calibration.',
        time_tolerance='Max absolute deviations about the B medians for touchdown and prior handover timing plus 2 ms. No A label tunes the window.')


def rotation(c):
    return Rotation.from_quat(c[[5,6,7,4]]).as_matrix()


def actual(q, chart, fork, c):
    """Executed clocks and original outcomes are always kept separate from geometry."""
    t,xyz,fz=native(q,3)
    target=chart.target
    if t[0]!=round(fork/MS)+1:
        raise ValueError('Non-causal replay start')
    frac=np.zeros_like(fz,dtype=float)
    for k in range(4):
        loaded=(fz[:,k]>=1.)&soft_mask(xyz[:,k,:2])
        select=np.flatnonzero(loaded)
        for part in range(0,len(select),384):
            ix=select[part:part+384]
            frac[ix,k]=overlap(xyz[ix,k,:2],target['rectangles'])/SOLE
    other=np.argwhere(frac[:,:3]>0)
    stop=int(other[0,0]) if len(other) else len(t)
    hit=frac[:,3]
    lengths=[(a,b-a-1) for a,b in runs(hit[:stop]>=.20)]
    qualified=next((a for a,n in lengths if n>=200),None)
    loaded=(fz[:,3]>=1.)&soft_mask(xyz[:,3,:2])
    grid=clearance(xyz[loaded,3,:2],chart.boxes)
    grid_idx=np.flatnonzero(loaded)[grid<0.]
    first=np.flatnonzero(hit>0.)
    result=dict(loaded_overlap=bool(len(first)),peak_overlap=float(hit.max()),
        native_samples=len(t),record_end_s=t[-1]*MS,
        sustained=qualified is not None,continuous_ms=.2*max((n for a,n in lengths),default=0),
        first_qualified_s=None if qualified is None else t[qualified]*MS,
        first_interference=None if not len(other) else dict(leg=int(other[0,1]),t=t[stop]*MS),
        grid_loaded_ticks=len(grid_idx),grid_min_mm=float(grid.min()*1000) if len(grid) else None,
        first_grid_s=None if not len(grid_idx) else t[grid_idx[0]]*MS)
    return result,(t,xyz,fz)


def branch(q,s,ref,m,delay):
    fork=s['fork_s'];mode=ref['mode'];target=s['pre_action_public']['target']
    c=np.load(q/'trajectory.npz')['control'].astype(float)
    expiry=s['registered_fork_s']+11.
    intent=Intent(mode,target,m,fork,expiry,delay)
    if intent.chart.keys!=sorted(tuple(x) for x in s['treated_cell_keys']):
        raise ValueError('Public world cell coverage differs from treatment')
    measured,(t,xyz,fz)=actual(q,intent.chart,fork,c)
    if measured['sustained']!=ref['local_40ms']:
        raise ValueError('Legacy source or native contact mismatch')
    rr=[v for v in read(q/'b0-swings.json') if v['leg']==3 and v['time_s']>=fork-1.e-8]
    result=read(q/'result.json')
    commits=[v for v in result['events'] if v['event']=='support_commit']
    issues=[v for v in result['events'] if v['event']=='option_issued']
    if mode==WAIT and delay['available']:
        # Mark a matching historical hold only. No fictitious shifted continuation.
        z=delay['selected']['commit_s']
        intent.held=any(x['option']==WAIT and abs(x['t']-z)<=m.tolerance_s for x in commits)
    chosen_index=None;trace=[]
    for j,z in enumerate(rr[:3]):
        when=z['time_s'];ix=round((when-fork)/.002)
        if abs(c[ix,0]-when)>2.e-6:
            raise ValueError('No exact pre-lift control row')
        R=rotation(c[ix])
        old_commit=next(e for e in reversed(commits) if e['t']<=when+1.e-8 and TARGET in e['pair'])
        old_issue=next(e for e in reversed(issues) if e['t']<=old_commit['t']+1.e-8)
        nominal=np.asarray(z['nominal'])
        target_xy=target['xy'] if old_commit['b0_mode']==2 else None
        old_shift,_,_=resolved_offset(3,nominal,R,old_commit['b0_mode'],old_commit['action'],target_xy)
        if np.max(np.abs(old_shift-z['delta_m']))>1.e-6:
            raise ValueError('Frozen B0 endpoint mismatch')
        pre=intent.pick
        # Identical nominal and orientation for preview and actual liftoff.
        a=intent.evaluate(when,TARGET,nominal,R,execute=False)
        if intent.pick is not pre:
            raise ValueError('Preview changed intent')
        b=intent.evaluate(when,TARGET,nominal,R,execute=True)
        if not np.array_equal(a[0],b[0]):
            raise ValueError('Preview and lift disagree')
        selected=pre is None and intent.pick is not None
        if selected:
            chosen_index=j+1
        # This output block labels historical execution only, after the decision.
        stop=rr[j+1]['time_s'] if j+1<len(rr) else t[-1]*MS
        loaded=np.flatnonzero((t*MS>=when+.1)&(t*MS<stop)&(fz[:,3]>=1.))
        first=int(loaded[0]) if len(loaded) else None
        trace.append(dict(lift_s=when,prior_issue_s=old_issue['t'],prior_mask=old_issue['mask'],
              prior_support_s=old_commit['t'],pair=old_commit['pair'],old_option=old_commit['option'],
              old_b0=old_commit['b0_mode'],old_guided=z['guided'],nominal_xy=nominal[:2].tolist(),
              recorded_target_xy=z['landing'][:2],recorded_first_load_s=None if first is None else t[first]*MS,
              recorded_realized_xy=None if first is None else xyz[first,3,:2].tolist(),
              actual_Fz_N=None if first is None else float(fz[first,3]),new_selected=selected,
              new_intended_xy=(nominal[:2]+a[0][:2]).tolist()))
    return dict(parent=s['id'],fork=fork,source_sha256=s['parent_support_sha256'],decision=mode,
        target_id=intent.target_id,world_cells=intent.chart.keys,leg=3,legal_window=[fork,expiry],expiry=expiry,
        history=ref['history'],actual_original=measured,task_original=ref['completed'],
        proposed_lift_ordinal=chosen_index,proposed=intent.pick,proposed_trace=trace,
        replay_state=intent.outcome or ('selected_geometry_only' if intent.pick else 'no_witness_in_recorded_window'),
        legacy_wait_matches_schedule=bool(intent.held) if mode==WAIT else None)



def chart_regression(s, p, q, target, m):
    """Cross the real planner, target runner and B0 path on recorded lift frames."""
    from w63.ef_joint import target_candidate
    c=np.load(q/'trajectory.npz')['control'].astype(float)
    all_swings=[z for z in read(q/'b0-swings.json') if z['time_s']>=s['fork_s']-1.e-8]
    n=eg=held=masked=immutable=nogeo=clipped=0
    max_error=max_legacy=0.
    near=0
    for z in all_swings:
        when=z['time_s'];ii=round((when-s['fork_s'])/.002)
        R=rotation(c[ii]);leg=z['leg'];nom=np.asarray(z['nominal'])
        vector=R[:2,0].copy();vector/=np.linalg.norm(vector)
        F=np.column_stack((vector,[-vector[1],vector[0]]))
        mask=(True,True,True,True)
        for bias in OFFSETS:
            si=np.r_[bias,0.,.07]
            actual=resolved_offset(leg,nom,R,0,si,None)[0][:2]
            expect=F@(bias*[1.,1. if leg in (0,2) else -1.])
            max_error=max(max_error,float(np.max(abs(actual-expect))))
            n+=1
        # Both signs of the actual bounded transfer, plus over-range projection.
        if leg!=TARGET:
            continue
        for b in [*OFFSETS,2*RADIUS[:2],-2*RADIUS[:2]]:
            dest=target_candidate(DETOUR,.05,b,mask,target,leg,nom,R)
            cmd=translate(DETOUR,.05,b,mask,target=target)
            projected=nom[:2]+resolved_offset(leg,nom,R,cmd[0],cmd[1],None)[0][:2]
            max_error=max(max_error,float(np.max(abs(projected-dest))))
            n+=1
            clipped+=int(np.any(abs(b)>RADIUS[:2]))
            legacy=np.asarray(target['xy'])+b
            if np.max(abs(target['xy']-nom[:2])) < .06:
                near+=1
                max_legacy=max(max_legacy,float(np.max(abs(legacy-projected))))
        guided=target_candidate(QUICK,.05,[0.,0.],mask,target,leg,nom,R)
        intended=nom[:2]+resolved_offset(leg,nom,R,2,[0.,0.,0.,.07],target['xy'])[0][:2]
        max_error=max(max_error,float(np.max(abs(intended-guided))))
        eg+=1
        held+=target_candidate(WAIT,.5,[.01,.01],mask,target,leg,nom,R) is None
        masked+=target_candidate(DETOUR,.05,[0.,0.],(True,True,True,False),target,leg,nom,R) is None
        immutable+=target_candidate(DETOUR,.05,[0.,0.],mask,target,leg,nom,R,committed=True) is None
        nogeo+=target_candidate(DETOUR,.05,[0.,0.],mask,None,leg,nom,R) is None
    if max_error>1.e-12 or not eg==held==masked==immutable==nogeo:
        raise ValueError('New transfer chart did not agree with B0')
    return dict(body_to_world_and_planner=n,RR_guided=eg,no_hold_XY=held,masked=masked,
                already_committed=immutable,no_target=nogeo,clipped=clipped,max_error_m=max_error,
                within_60mm_rows=near,old_where_plus_bias_max_error_m=max_legacy)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('jobs', type=Path)
    parser.add_argument('output', type=Path)
    args=parser.parse_args()
    m,cal=calibrate(args.jobs)
    print('B calibration',cal,flush=True)
    old=read(NATIVE/'rv3-native.json')
    parents={};rows=[];maps=[]
    for source in old['parents']:
        name=source['id']
        p=args.jobs/name
        s=read(p/'split.json')
        if round(s['confirmed_release_s']/MS)!=source['flight_confirm_tick']:
            raise ValueError('FR release identity changed')
        ctx=s['pre_action_public'];target=ctx['target']
        pubs=[x['plan_publication'][3] for x in requests(p/'common') if x['sample_time_s']<=s['fork_s']]
        pub=pubs[-1]
        # Last pre-split body yaw. The old wait result is not used to plan.
        c=np.load(p/'common/trajectory.npz')['control'].astype(float)
        if c[-1,0] > s['fork_s']:
            raise ValueError('Non-causal orientation')
        delay=plan_delay(FootChart(target,m),pub,s['fork_s'],ctx['v_ref'],rotation(c[-1]),
                         .50,s['registered_fork_s']+11.)
        parents[name]=dict(fork_s=s['fork_s'],release_s=s['confirmed_release_s'],source_tick=source['reg_tick'],
           public_target_xy=target['xy'],prior_forecast=pub,prior_yaw_s=float(c[-1,0]),delay=delay,
           split_sha256=hashlib.sha256((p/'split.json').read_bytes()).hexdigest())
        maps.append(chart_regression(s,p,p/'loaded-0',target,m))
        for ref in old['branches']:
            if ref['id']!=name:
                continue
            q=p/f"{ref['history']}-{ref['mode']}"
            rows.append(branch(q,s,ref,m,delay))
        print(name, len(rows), delay['reason'], flush=True)
    quick_errors=[]
    old_wait_matches=[]
    for b in rows:
        prediction=parents[b['parent']]['delay']
        if b['decision']==QUICK and b['actual_original']['first_qualified_s'] is not None and 'quick_estimate_s' in prediction:
            err=b['actual_original']['first_qualified_s']-prediction['quick_estimate_s']
            quick_errors.append(float(err))
            b['quick_onset_minus_prediction_s']=float(err)
        if b['decision']==WAIT:
            old_wait_matches.append(bool(b['legacy_wait_matches_schedule']))
    regression={k:sum(v[k] for v in maps) if 'error' not in k else max(v[k] for v in maps) for k in maps[0]}
    summary={}
    for mode,label in enumerate(('quick','protect','wait','detour')):
        values=[r for r in rows if r['decision']==mode]
        margins=[r['proposed']['margin_m']*1000 for r in values if r['proposed'] is not None]
        summary[label]=dict(n=len(values), any_original=sum(x['actual_original']['loaded_overlap'] for x in values),
          original_201=sum(x['actual_original']['sustained'] for x in values),
          original_grid_load=sum(x['actual_original']['grid_loaded_ticks']>0 for x in values),
          original_route_pass=sum(x['task_original'] for x in values),
          proposed_ordinal=dict(Counter(str(x['proposed_lift_ordinal']) for x in values)),
          proposed_disposition=dict(Counter(x['replay_state'] for x in values)),
          selected_clearance_p0_median_max_mm=np.percentile(margins,[0,50,100]).tolist() if margins else None)
    report=dict(schema='w63-next-r1-address-chart-v1',calibration=cal,parents=parents,
       summary=summary,geometry_regression=regression,
       delay_diagnostics=dict(quick_sustained_onset_errors_n=len(quick_errors),
          quick_abs_error_ms_p0_median_max=np.percentile(np.abs(quick_errors)*1000,[0,50,100]).tolist(),
          quick_inside_independent_tolerance=int(np.sum(np.abs(quick_errors)<=m.tolerance_s)),
          old_wait_commit_inside_scheduled_interval=sum(old_wait_matches),
          old_wait_attempts=len(old_wait_matches),
          speed_difference='Historical wait requested 0.045 m/s already at the fork. New coupled wait keeps 0.215 m/s to the legal hold before braking. A matched hold clock alone cannot establish the same landing or dynamic feasibility.'),
       delayed_kinematic_only=sum(x['delay']['available'] for x in parents.values()),
       new_closed_loop_queries=0,new_physics_steps=0,new_model_steps=0,new_qp=0,
       new_policy_updates=0,B1_authorized_by_this_replay=False,
       scope='The old 52 trajectories remain unchanged. Native first three recorded chunks resolve the local response only. The alternative command is computed from the measured pre-lift nominal and orientation without reading future touchdown, load or controller state. Holding on a different prior step changes the trajectory. No old touchdown is assigned to a changed command.',
       unrun_original=12, branches=rows)
    args.output.write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('summary','geometry_regression','delayed_kinematic_only','delay_diagnostics')},indent=1))


if __name__=='__main__':
    main()
