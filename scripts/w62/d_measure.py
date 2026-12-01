"""Common-clock reduction of the recorded controller, plant and route. No simulator integration."""
import base64
from contextlib import contextmanager
import hashlib
import io
import json
import platform

import numpy as np

LEGS=('FL','FR','RL','RR')
PHASES=('initial_stand','outbound','turn','return','terminal_stand','complete','far_hold','home_hold','turn_home')
MOVING=(1,2,3,8)
EPS_T=1.e-9


def distribution(x):
    x=np.asarray(x,dtype=float).ravel()
    if not len(x):return dict(n=0,minimum=None,p05=None,p50=None,p95=None,p99=None,maximum=None)
    return dict(n=int(len(x)),minimum=float(x.min()),p05=float(np.percentile(x,5)),p50=float(np.percentile(x,50)),p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)),maximum=float(x.max()))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else None


def weighted_mean(x,w):
    return float(np.dot(x,w)/w.sum()) if w.sum()>0 else None


def vec_rms(x,w):
    m=weighted_mean(np.sum(x*x,axis=1),w)
    return float(np.sqrt(m)) if m is not None else None


def npz_bytes(raw,keys=None):
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        return {k:z[k] for k in (keys or z.files) if k in z}


def clock_indices(times,requested):
    ix=np.searchsorted(times,requested+EPS_T,side='right')-1
    return np.clip(ix,0,len(times)-1)


def join(parts):
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


TRACE=('time','qpos','qvel','rpy','q_target','torque','contact','actual_grf','feet_velocity','phase',
       'heading_target','command_velocity','feedback_s','mocap_quat')
CONTROL=('time','qacc','force','mpc_force','redistributed_force_target','measured_grf','mapped_u','tau_start',
         'predicted_hold_torque','planned_contact','observed_contact','confirmed_contact','load_bearing_contact',
         'transfer_fraction','transfer_support_pair','rolling_contact_velocity','body_acceleration_residual','angular_acceleration_residual','required_wrench',
         'solver_iterations','w62_setup_s','w62_solve_s','w62_transform_s','w62_map_s','w62_allocation_s',
         'w62_d_chart_rank','w62_d_chart_change','w62_d_geometry','w62_d_bias','w62_d_periodic','w62_d_applied_acceleration_edit')


def physical_columns(compact):
    cols=compact['physical_columns']
    s=lambda name:[cols.index(x) for x in name]
    return dict(t=s(['force_evaluation_time_s']),end=s(['post_integration_time_s']),
        fz=s(['grf_'+l+'_z' for l in LEGS]),force=s(['grf_'+l+'_'+a for l in LEGS for a in 'xyz']),
        vxy=s(['foot_velocity_'+l+'_'+a+'_m_s' for l in LEGS for a in 'xy']),
        contact=s(['contact_'+l for l in LEGS]),tau=s(['actuator_force_'+str(j) for j in range(12)]),
        unclipped=s(['unclipped_pd_request_'+str(j) for j in range(12)]),
        nonfoot=s(['nonfoot_grf_'+a for a in 'xyz']))


def rising_windows(t,fz,dt):
    peaks=[];rises=[];slopes=[];edge_count=0
    width=round(.020/dt)
    for i in range(4):
        starts=np.flatnonzero((fz[1:,i]>1.)&(fz[:-1,i]<=1.))+1
        edge_count+=len(starts)
        for start in starts:
            if start+width>len(t):continue
            block=fz[start:start+width,i];off=int(np.argmax(block));peak=float(block[off])
            rise=(off+1)*dt
            peaks.append(peak);rises.append(rise*1000.)
            slopes.append((peak-float(fz[start-1,i]))/rise)
    return dict(onsets_all=int(edge_count),complete_20ms=len(peaks),peak_20ms_N=distribution(peaks),
                rise_to_peak_from_last_subthreshold_ms=distribution(rises),mean_rise_to_peak_N_per_s=distribution(slopes))


def touchdown(t,fz,events,end,dt):
    recorded=[r for r in events if r['time_s']<=end+EPS_T]
    lifts={i:[r['time_s'] for r in recorded if r['kind']=='liftoff_committed' and l in r['legs']] for i,l in enumerate(LEGS)}
    signed=[];confirmed=[];censored=0;unmatched=0;eligible=0
    for i,label in enumerate(LEGS):
        starts=np.flatnonzero((fz[1:,i]>1.)&(fz[:-1,i]<=1.))+1
        for j,leave in enumerate(lifts[i]):
            expected=leave+.20
            if expected>end+EPS_T:censored+=1;continue
            eligible+=1;bound=lifts[i][j+1] if j+1<len(lifts[i]) else end+EPS_T
            ids=starts[(t[starts]>leave+EPS_T)&(t[starts]<bound)]
            if len(ids):signed.append((float(t[ids[0]])-expected)*1000.)
            else:unmatched+=1
            event=next((r for r in recorded if r['kind']=='actual_touchdown' and label in r['legs'] and
                        leave<r['time_s']<bound and '/swing-' in r.get('target_event_id','')),None)
            if event:confirmed.append((event['time_s']-expected)*1000.)
    return dict(committed_lands_inside=eligible,planned_after_cut=censored,no_physical_edge=unmatched,
        early_5kHz=int(sum(v < -dt*500 for v in signed)),late_5kHz=int(sum(v > dt*500 for v in signed)),
        within_half_substep_5kHz=int(sum(abs(v)<=dt*500 for v in signed)),
        physical_signed_ms=distribution(signed),physical_mean_signed_ms=float(np.mean(signed)) if signed else None,
        confirmed_controller_signed_ms=distribution(confirmed))


def bearing_recovery(t,planned,bearing,transfer,outgoing):
    duration=[];lost=0;no_recovery=0;during_release=0
    for leg in range(4):
        # A previously load-bearing source leg loses support while its stance is still scheduled.
        # A scheduled lift and a new touchdown are distinct events.
        starts=np.flatnonzero(bearing[:-1,leg]&~bearing[1:,leg]&planned[:-1,leg]&planned[1:,leg])+1
        for k in starts:
            lost+=1
            during_release+=int((transfer[k]>0 and outgoing[k,leg]) or (transfer[k-1]>0 and outgoing[k-1,leg]))
            stop=np.flatnonzero(~planned[k:,leg]|bearing[k:,leg])
            if len(stop) and bearing[k+stop[0],leg] and planned[k+stop[0],leg]:
                duration.append((t[k+stop[0]]-t[k])*1000)
            else:no_recovery+=1
    return dict(losses_during_planned_stance=lost,outgoing_during_registered_transfer=during_release,other_planned_stance_losses=lost-during_release,regained_same_stance=len(duration),
                not_regained_before_lift_or_cut=no_recovery,same_stance_recovery_ms=distribution(duration))


def reduce_window(meta,inputs,events,end):
    z,p,c=inputs
    t=z['time'];dt=np.clip(np.minimum(t[1:],end)-t[:-1],0.,None)
    use=dt>EPS_T;w=dt*np.isin(z['phase'][:-1],MOVING)
    energy=np.abs(z['torque'][:-1]*z['qvel'][:-1,6:]).sum(1)*w
    path=np.linalg.norm(np.diff(z['qpos'][:,:2],axis=0),axis=1)*np.divide(w,np.diff(t),out=np.zeros_like(w),where=np.diff(t)>0)
    curve=np.column_stack((np.r_[0.,np.cumsum(path)],np.r_[0.,np.cumsum(energy)],np.r_[0.,np.cumsum(w)]))
    last=int(np.searchsorted(t,end+EPS_T,side='right')-1);speed=z['qvel'][:-1,:2]-z['command_velocity'][:-1,:2]
    tilt=z['rpy'][:-1,:2];yaw=np.arctan2(np.sin(z['rpy'][:-1,2]-z['heading_target'][:-1]),np.cos(z['rpy'][:-1,2]-z['heading_target'][:-1]))
    pdt=meta['physical_dt'];ctrl_dt=meta['control_dt']
    pt=p['t'][:,0];pe=p['end'][:,0]
    chosen=(pe<=end+EPS_T)&(pt<end-EPS_T)
    pt=pt[chosen];wd=pe[chosen]-pt
    fz=p['fz'][chosen];real=p['force'][chosen].reshape(-1,4,3)
    vxy=p['vxy'][chosen].reshape(-1,4,2);tau=p['tau'][chosen];raw=p['unclipped'][chosen]
    tq=np.asarray(meta['torque_range'])
    physical_phase=z['phase'][clock_indices(t,pt)]
    phmove=np.isin(physical_phase,MOVING)
    load=meta['perturbation'].get('hanging_mass_kg',0.)*(physical_phase!=0)
    mg=(meta['mass_kg']+load)*9.81
    # Preserve the observed command clock and exclude a terminal command with no subsequent plant hold.
    ct=c['time'];cmask=ct<end-EPS_T;cc=ct[cmask];cw=np.minimum(ctrl_dt,np.maximum(end-cc,0.))
    move=np.isin(z['phase'][clock_indices(t,cc)],MOVING)
    scheduled=c['planned_contact'][cmask].astype(bool);obs=c['observed_contact'][cmask].astype(bool);bearing=c['load_bearing_contact'][cmask].astype(bool)
    outgoing=~np.any(np.arange(4)[None,:,None]==c['transfer_support_pair'][cmask,None,:],axis=2)
    measured=c['measured_grf'][cmask];solved=c['force'][cmask];proposed=c['mpc_force'][cmask]
    target=c['redistributed_force_target'][cmask];on=measured[:,:,2]>1.
    slip=np.linalg.norm(c['rolling_contact_velocity'][cmask,:,:2],axis=2)
    ix=clock_indices(ct,pt);sub=np.rint((pt-ct[ix])/pdt).astype(int)
    aligned=(sub>=0)&(sub<round(ctrl_dt/pdt))&(np.abs(pt-ct[ix]-sub*pdt)<1e-7)
    hold=c['predicted_hold_torque'][ix[aligned],sub[aligned]] if aligned.any() else np.empty((0,12))
    desired=c['mapped_u'][cmask];applied=z['q_target'][clock_indices(t,cc)]
    torque_bound=(np.abs(tau-tq[:,0])<=1e-6)|(np.abs(tau-tq[:,1])<=1e-6)
    excess=(raw<tq[:,0])|(raw>tq[:,1])
    pos=z['qpos'][last,:3];max_x=float(z['qpos'][:last+1,0].max())
    route={}
    for phase in ('outbound','turn','return','terminal_stand','complete'):
        row=next((e for e in meta['transitions'] if e['phase']==phase and e['time_s']<=end+EPS_T),None)
        route[phase]=float(row['time_s']) if row else None
    first=meta.get('first_completion_s');tr=meta['traversal']
    route.update(final_base_xyz_m=pos.tolist(),max_x_m=max_x,final_origin_distance_m=float(np.linalg.norm(pos[:2])),
                 crossed_strip_without_lateral_exit=bool(tr.get('completed') and tr.get('east_exit_s') is not None and tr['east_exit_s']<=end+EPS_T),
                 arrived_far=bool(route['turn'] is not None),returned_to_terminal_stand=bool(route['terminal_stand'] is not None),
                 stable_home_task_complete=bool(first is not None and first<=end+EPS_T))
    out=dict(through_s=float(end),trace_500Hz_intervals=int(use.sum()),controller_ticks=int(cmask.sum()),force_5000Hz_samples=len(pt),elapsed_force_s=float(wd.sum()),
      motion=dict(actual_s=float(w.sum()),path_m=float(path.sum()),absolute_joint_work_J=float(energy.sum()),
        work_J_per_m=float(energy.sum()/path.sum()) if path.sum()>0 else None),
      route=route,
      tracking=dict(planar_velocity_ISE=float(np.sum(np.sum(speed*speed,axis=1)*w)),moving_velocity_vector_RMSE_m_s=vec_rms(speed,w),
        moving_tilt_RMS_rad=vec_rms(tilt,w),moving_heading_RMS_rad=vec_rms(yaw[:,None],w),
        minimum_base_z_m=float(z['qpos'][:last+1,2].min()),body_acceleration_residual_RMS_m_s2=vec_rms(c['body_acceleration_residual'][cmask],cw),
        angular_acceleration_residual_RMS_rad_s2=vec_rms(c['angular_acceleration_residual'][cmask],cw)),
      force=dict(measured_leg_peak_N=fz.max(axis=0).tolist(),measured_leg_normal_impulse_Ns=(wd[:,None]*fz).sum(0).tolist(),
        measured_total_normal_mean_N=weighted_mean(fz.sum(1),wd),
        max_per_foot_tangential_force_N=np.linalg.norm(real[:,:,:2],axis=2).max(axis=0).tolist(),peak_nonfoot_N=float(np.linalg.norm(p['nonfoot'][chosen],axis=1).max()),
        gravity_reference_shortfall_Ns=float((np.maximum(mg-fz.sum(1),0.)*wd).sum()),
        requested_vertical_wrench_shortfall_Ns=float((np.maximum(c['required_wrench'][cmask,2]-measured[:,:,2].sum(1),0.)*cw).sum()),
        intended_to_redistributed_RMS_N=rms(target-proposed),target_to_solved_RMS_N=rms(solved-target),
        solved_to_measured_RMS_N=rms(measured-solved)),
      contact=dict(planned_without_observed_foot_s=float(np.sum((scheduled&~obs)*cw[:,None])),
        observed_unscheduled_foot_s=float(np.sum((~scheduled&obs)*cw[:,None])),planned_stance_foot_s=float(np.sum(scheduled*cw[:,None])),
        bearing_rolling_slip_integral_m=float(np.sum(slip*on*cw[:,None]*move[:,None])),
        loaded_geom_center_travel_5000Hz_m=float(np.sum(np.linalg.norm(vxy,axis=2)*(fz>1)*wd[:,None]*phmove[:,None])),
        loaded_foot_time_on_motion_s=float(np.sum((fz>1)*wd[:,None]*phmove[:,None])),
        bearing_recovery=bearing_recovery(cc,scheduled,bearing,c['transfer_fraction'][cmask],outgoing),touchdown=touchdown(pt,fz,events,end,pdt),
        impact=rising_windows(pt,fz,pdt)),
      actuator=dict(measured_abs_joint_torque_peak_Nm=np.max(np.abs(tau),axis=0).tolist(),measured_RMS_Nm=rms(tau),
        near_hard_limit_joint_samples=int(torque_bound.sum()),near_hard_limit_fraction=float(torque_bound.mean()),
        raw_PD_outside_hard_limit_joint_samples=int(excess.sum()),raw_PD_outside_fraction=float(excess.mean()),
        predicted_hold_vs_measured_RMS_Nm=rms(hold-tau[aligned]),matched_5kHz_hold_substeps=int(aligned.sum()),
        controller_mapped_vs_applied_q_RMS_rad=rms(desired-applied),controller_mapped_vs_applied_max_abs_rad=float(np.max(np.abs(desired-applied)))),
      timing=dict(end_to_end_feedback_ms=distribution(1000*z['feedback_s'][:-1][use]),budget_s=ctrl_dt,
        feedback_missed=int((z['feedback_s'][:-1][use]>ctrl_dt).sum()),reduced_WBC_total_ms=distribution(1000*sum(c[k][cmask] for k in ('w62_setup_s','w62_solve_s','w62_transform_s','w62_map_s'))),
        transform_setup_solve_map_ms={k:distribution(1000*c[k][cmask]) for k in ('w62_transform_s','w62_setup_s','w62_solve_s','w62_map_s')},
        wrench_allocation_ms=distribution(1000*c['w62_allocation_s'][cmask]),WBC_iterations=distribution(c['solver_iterations'][cmask])))
    d={}
    if 'w62_d_applied_acceleration_edit' in c:
        for name,col in [('geometry','w62_d_geometry'),('aperiodic','w62_d_bias'),('periodic','w62_d_periodic'),('combined_edit','w62_d_applied_acceleration_edit')]:
            vals=c[col][cmask];non=np.any(vals!=0,axis=1)
            d[name]=dict(nonzero_ticks=int(non.sum()),eligible_recorded_ticks=len(non),nonzero_fraction=float(non.mean()),
                 recorded_motion_ticks=int(move.sum()),nonzero_motion_ticks=int((non&move).sum()),
                 nonzero_motion_fraction=float(np.mean(non[move])) if np.any(move) else None,
                 linear_RMS_m_s2=vec_rms(vals[:,:3],cw),angular_RMS_rad_s2=vec_rms(vals[:,3:],cw))
        changed=c['w62_d_chart_change'][cmask].astype(bool)
        d['same_chart_successor_ticks']=int((~changed[1:]).sum())
        d['possible_successor_ticks']=max(0,len(changed)-1)
        phases=[e['time_s'] for e in events if e['kind']=='liftoff_committed' and set(e['legs'])=={'FR','RL'} and e['time_s']<=end+EPS_T]
        d['observed_FR_RL_phase_origins']=len(phases);d['completed_phase_intervals']=max(0,len(phases)-1)
        d['observable_after_first_phase_origin_ticks']=int((cc>=phases[0]-EPS_T).sum()) if phases else 0
        if meta['method'] in ('geometry','geometry_phase'):
            ranks,n=np.unique(c['w62_d_chart_rank'][cmask],return_counts=True)
            d['sampled_rank_counts']={str(a):int(b) for a,b in zip(ranks,n)}
            d['changed_charts']=int(np.count_nonzero(c['w62_d_chart_change'][cmask]))
    else:d['identity']='Registered base has no task-space observer or D correction.'
    out['D_observation_and_action']=d
    return out,curve


def measure(meta,read_input):
    records=[]; physical=[]; control=[];trace=None;events=None
    columns=physical_columns(meta)
    for item in meta['files']:
        raw=read_input(item)
        n=len(raw);h=hashlib.sha256(raw).hexdigest()
        if n!=item['bytes'] or (item.get('sha256') and h!=item['sha256']):raise ValueError('Retained input mismatch: '+item['name'])
        records.append([item['name'],n,h]);kind=item['role']
        if kind=='trajectory':trace=npz_bytes(raw,TRACE)
        elif kind=='events':events=[json.loads(x) for x in raw.splitlines() if x.strip()]
        elif kind=='control':control.append(npz_bytes(raw,CONTROL))
        elif kind=='physical':
            values=npz_bytes(raw,['physical'])['physical']
            physical.append({k:np.ascontiguousarray(values[:,inds]) for k,inds in columns.items()})
    controls=join(control);plant=join(physical)
    if trace is None or events is None or not controls or not plant:raise ValueError('Incomplete native evidence streams')
    if len(plant['t'])!=meta['physical_samples'] or len(controls['time'])!=meta['expected_controller_ticks']:
        raise ValueError('Physical/controller row clock differs from the native manifest')
    out={};curves={}
    for end in meta['ends']:
        win,curve=reduce_window(meta,(trace,plant,controls),events,end)
        key=f'{end:.6f}';out[key]=win;curves[key]=curve
    b=io.BytesIO();np.savez_compressed(b,**curves)
    return dict(attempt=meta['attempt'],input_spec=meta['input_spec'],reducer_sha256=meta['reducer_sha256'],
        python=platform.python_version(),numpy=np.__version__,added_physical_substeps=0,
        verified_input_files=len(records),verified_input_bytes=sum(v[1] for v in records),
        input_member_manifest_sha256=hashlib.sha256(json.dumps(records,separators=(',',':')).encode()).hexdigest(),
        windows=out,curve_npz_base64=base64.b64encode(b.getvalue()).decode('ascii'))
