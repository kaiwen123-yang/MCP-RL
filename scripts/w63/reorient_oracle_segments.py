"""Work and travelled XY distance across the registered home + 0.70m world-x plane."""
import json
from pathlib import Path
import numpy as np

SIM_DT=.0002
CTL_DT=.002


def power_ticks(signal):
    # The native writer stores post-step qvel[12], applied actuator force[12] in this order.
    return SIM_DT*np.abs(signal[:,1:13].astype(float)*signal[:,13:25].astype(float)).sum(axis=1)


def common_stream(folder):
    with np.load(folder/'trajectory.npz') as z:c=z['control']
    chunks=[];work=[]
    for f in sorted(folder.glob('actuation-*.npz')):
        with np.load(f) as z:a=z['signal']
        chunks.append(np.rint(a[:,0].astype(float)/SIM_DT).astype(np.int64))
        work.append(power_ticks(a))
    return dict(native_ticks=np.concatenate(chunks),increments=np.concatenate(work),
                ctrl_tick=np.rint(c[:,0].astype(float)/CTL_DT).astype(np.int64),body_xy=c[:,1:3].astype(float),body_twist=c[:,20:26].astype(float))


def phases(folder):
    result=[]
    p=folder/'w44/transitions.jsonl'
    if p.exists():
        with p.open() as f:
            for line in f:
                d=json.loads(line)
                if d.get('next_phase') is not None:result.append((d['time_s'],d['next_phase'],'measured-transition'))
    for r in json.loads((folder/'b0-decisions.json').read_text()):
        if 'phase' in r:result.append((r['time_s'],r['phase'],'measured-handover'))
    return result


def route_segments(point,row,common,branch,common_dir,branch_dir):
    tick=np.r_[common['native_ticks'],branch['native_ticks']]
    increments=np.r_[common['increments'],branch['increments']]
    t0=point['registered_fork_s'];end=row['query_interval_s'][1]
    ct=np.r_[common['ctrl_tick'],branch['ctrl_tick']]
    if not (np.all(np.diff(tick)==1) and np.all(np.diff(ct)==1) and tick[0]==round(t0/SIM_DT)+1 and
            tick[-1]==round(end/SIM_DT) and ct[0]==round(t0/CTL_DT)):
        raise ValueError('Source and option do not share a contiguous measured clock.')
    # Exact crossing is bracketed by consecutive 500Hz poses and linearly localized in that segment.
    ts=ct*CTL_DT;xy=np.vstack([common['body_xy'],branch['body_xy']]);x=xy[:,0].astype(float)
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    cumulative=np.r_[0.,np.cumsum(increments)];wt=np.r_[tick[0]-1,tick]*SIM_DT
    plane=float(point['home_xy'][0])+.70
    history=sorted(set(phases(common_dir)+phases(branch_dir)))
    returning=next(((float(t),src) for t,ph,src in history if ph=='return' and t>=t0-.00001),None)
    def mark(i):
        ratio=float((plane-x[i])/(x[i+1]-x[i]));t=float(ts[i]+ratio*CTL_DT)
        observed=[ph for tt,ph,_ in history if tt<=t+1e-9]
        return dict(absolute_s=t,pose_bracket_s=[float(ts[i]),float(ts[i+1])],
                    phase_last_observed=observed[-1] if observed else None,
                    cumulative_work_J=float(np.interp(t,wt,cumulative)),
                    cumulative_path_xy_m=float(distance[i]+ratio*(distance[i+1]-distance[i])))
    outward=None
    for i in np.flatnonzero((x[:-1]<plane)&(x[1:]>=plane)):
        m=mark(i)
        if m['phase_last_observed']=='outbound':
            outward=m;break
    inward=None
    if returning and outward:
        for i in np.flatnonzero((x[:-1]>plane)&(x[1:]<=plane)):
            m=mark(i)
            if m['absolute_s']>=returning[0]-1e-9 and m['absolute_s']>outward['absolute_s']:
                inward=m;break
    report=dict(plane_world_x_m=plane,required_direction='world +x outward then -x after observed return',
        primary_unchanged_J=row['work_J'],reintegrated_full_J=float(cumulative[-1]),
        raw_minus_receipt_J=float(cumulative[-1]-row['work_J']),absolute_raw_vs_receipt_error_J=abs(float(cumulative[-1]-row['work_J'])),
        shared_prefix_work_J=float(common['increments'].sum()),shared_prefix_included_in_outward=True,
        outward_crossing=outward,return_phase_confirmed=returning,return_crossing=inward,physical_end_s=end,
        last_recorded_pose_s=float(ts[-1]),terminal_pose_lag_s=float(end-ts[-1]),actual_xy_path_sampled_m=float(distance[-1]),
        terminal_home_error_m=row['home_error_m'],stable=row['stable_terminal'],route_complete=row['route_returned'],
        first_home_stability_confirmation_s=None,post_confirmation_work_to_24s_J=None,
        eligible=bool(row['success'] and row['first_committed_requested_mode'] and outward and inward),
        window_method='5kHz poststep abs(torque*qdot) rectangle quadrature; fractional 0.2ms work only at 500Hz linearly localized crossing. XY path is the 500Hz measured polyline through the final recorded pose.',
        matched_work_J=None,outward_work_J=None,return_work_J=None,excluded_turn_or_overshoot_work_J=None,
        matched_xy_path_m=None,outward_xy_path_m=None,return_xy_path_to_last_pose_m=None,excluded_xy_path_m=None)
    if not report['eligible']:return report
    # Explanatory only: locate the first already observed 100ms home/stability interval.
    # Net work after that timestamp may include later corrective motion.
    twist=np.vstack([common['body_twist'],branch['body_twist']])
    stable=(ts>=max(returning[0],inward['absolute_s']))&(np.linalg.norm(xy-point['home_xy'],axis=1)<=.12)
    stable&=(np.linalg.norm(twist[:,:3],axis=1)<.10)&(np.linalg.norm(twist[:,3:],axis=1)<.35)
    edges=np.diff(np.r_[False,stable,False].astype('i1'))
    for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        if b-a>=51:
            confirmed=float(ts[a+50])
            report.update(first_home_stability_confirmation_s=confirmed,
                          post_confirmation_work_to_24s_J=float(cumulative[-1]-np.interp(confirmed,wt,cumulative)))
            break
    out=outward['cumulative_work_J'];back=float(cumulative[-1]-inward['cumulative_work_J'])
    skipped=float(inward['cumulative_work_J']-out)
    do=outward['cumulative_path_xy_m'];di=float(distance[-1]-inward['cumulative_path_xy_m'])
    report.update(matched_work_J=out+back,outward_work_J=out,return_work_J=back,
                  excluded_turn_or_overshoot_work_J=skipped,work_identity_error_J=out+back+skipped-float(cumulative[-1]),
                  matched_xy_path_m=do+di,outward_xy_path_m=do,return_xy_path_to_last_pose_m=di,
                  excluded_xy_path_m=float(inward['cumulative_path_xy_m']-do))
    return report
