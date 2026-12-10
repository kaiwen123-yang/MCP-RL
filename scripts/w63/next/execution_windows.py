"""R2 A. Physical clock windows, matched healthy carrier, native QP proof and queue factors."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib, json
import numpy as np
import mujoco
from w63.next.execution_certificates import ROOT,OUT,JOBS,read,save,sha,stamp
from w63.next.execution_ports import chunks,inf,margin,first
from scipy.spatial.transform import Rotation
CF='time force transfer_support_pair transfer_fraction event_mode active_wbc_contact planned_contact measured_grf tau_start tau_mean solver_iterations solver_primal_residual solver_dual_residual q_joint v_joint w62_allocation_iterations w62_transfer_weights w62_weighted_rank w62_weighted_singular_values required_wrench w62_feasible_wrench'.split()
EX='w63_observation_time w63_predicted_q w63_predicted_v w63_measured_contact observed_contact w63_application_time'.split()
PF='time mapped issued committed applied bias_est'.split()
NAMES=('FL','FR','RL','RR')
def bitmask(v):return int(np.sum(np.asarray(v)*[1,2,4,8]))
def stats(v):
    return None if not len(v) else [float(z) for z in np.percentile(v,[0,50,100])]
def clean(value):
    if isinstance(value,(np.integer,np.floating,np.bool_)):return value.item()
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.ndarray):return np.round(value,8).tolist() if value.dtype.kind=='f' else value.tolist()
    return value

def subset(path,pattern,fields,last=0):
    paths=sorted(path.glob(pattern))[-last:]
    pieces=[]
    for p in paths:
        with np.load(p) as z:pieces.append({k:z[k] for k in fields})
    return {k:np.concatenate([a[k] for a in pieces]) for k in fields}

def command_audit(port,phase,cfg):
    bias=np.asarray(cfg['perturbation'].get('position_bias_rad',np.zeros(12)))
    active=phase!=0;delay=active&bool(cfg['perturbation'].get('command_delay_ticks'))
    estimated=np.vstack([np.zeros(12),port['applied'][:-1]-port['committed'][:-1]])
    prev=np.vstack([port['issued'][0],port['issued'][:-1]])
    observed=dict(sensed=inf(estimated-port['bias_est']),
        issue=inf(port['mapped']-active[:,None]*estimated*cfg['settings']['queue']-port['issued']),
        commit=inf(np.where(delay[:,None],prev,port['issued'])-port['committed']),
        plant=inf(port['applied']-port['committed']-active[:,None]*bias))
    assert max(observed.values())<1e-12
    return dict(ticks=len(phase),delayed=int(delay.sum()),max_abs_rad=observed,
                first_measured_bias_s=first(port['time'],np.max(abs(estimated),axis=1)>1e-12),
                first_perturbation_s=first(port['time'],active))

def d2(key):
    ticket=read(JOBS/key/'receipt.json');raw=Path(ticket['raw']);native=Path(ticket['native_result'])
    assert sha(native)==ticket['native_sha256']
    contract=JOBS/key/'execution-contract.json';assert sha(contract)==ticket['contract_sha256']
    cfg=read(contract)['w63'];rec=raw/'w55-f'
    p=chunks(rec,'w63-port-*.npz',PF);n=len(p['time'])
    # Success references are used only inside the first 11 s. Stop reading after that.
    batch=[]
    for f in sorted(rec.glob('control-*.npz')):
        with np.load(f) as z:
            if z['w63_observation_time'][0]>11:break
            batch.append({k:z[k] for k in CF+EX})
    c={k:np.concatenate([a[k] for a in batch]) for k in CF+EX}
    nobs=len(c['time'])
    with np.load(raw/'trajectory.npz') as z:
        tr={k:z[k] for k in ['time','qpos','qvel','rpy','phase','torque','command_velocity','actual_grf','total_ground_force','diagnostic_time','q_target','unclipped_pd_request']}
    assert inf(tr['time'][:n]-p['time'])<1e-8 and inf(tr['q_target'][:n]-p['applied'])<1e-12
    assert inf(c['w63_observation_time']-p['time'][:nobs])<1e-8
    model=mujoco.MjModel.from_binary_path(str(raw/'model.mjb'))
    phase=tr['phase'][:n];audit=command_audit(p,phase,cfg)
    return dict(key=key,ticket=ticket,cfg=cfg,raw=raw,c=c,p=p,tr=tr,audit=audit,
        mass=float(model.body_mass.sum()),lim=model.jnt_range[model.actuator_trnid[:,0]],ctrl=model.actuator_ctrlrange.copy(),
        torque=model.actuator_forcerange.copy(),slope=read(rec/'manifest.json')['config']['force_pyramid_slope'],
        ref=(cfg['source_W59_contract_sha256'],cfg['parent_actor_sha256']),t=c['w63_observation_time'])

def now(x,i):
    c=x['c'];tr=x['tr'];p=x['p'];t=x['t']
    grf=tr['actual_grf'][i];leg=grf[:,2]>=1;f=c['force'][i];on=c['active_wbc_contact'][i]
    slope=x['slope'];q=tr['qpos'][i,7:];v=tr['qvel'][i,6:]
    joint=x['lim'];room=np.minimum(q-joint[:,0],joint[:,1]-q)
    after=q+.002*v
    a=dict(s=t[i],row_s=c['time'][i],z_m=tr['qpos'][i,2],vz_mps=tr['qvel'][i,2],
        roll_pitch_deg=np.rad2deg(tr['rpy'][i,:2]),leg_load_mask=bitmask(leg),active_mask=bitmask(on),
        transfer_pair=c['transfer_support_pair'][i],events=c['event_mode'][i],transfer=c['transfer_fraction'][i],
        measured_Fz_N=grf[:,2],support_minus_gravity_N=tr['total_ground_force'][i,2]-9.81*(x['mass']+x.get('load',0.)),
        nearest_joint=int(np.argmin(room)),joint_slack_rad=room.min(),q_plus_2ms_v_slack_rad=margin(after,joint),
        WBC_pyramid_slack_N=float((slope*f[on,2]-np.max(abs(f[on,:2]),axis=1)).min()) if on.any() else None,
        target_tau_Nm=c['tau_start'][i],actual_tau_Nm=tr['torque'][i],
        target_tau_slack_Nm=margin(c['tau_start'][i],x['torque']),actual_tau_slack_Nm=margin(tr['torque'][i],x['torque']),
        WBC_iterations=c['solver_iterations'][i],primal=c['solver_primal_residual'][i],dual=c['solver_dual_residual'][i],
        allocation_iters=c['w62_allocation_iterations'][i],allocation_rank=c['w62_weighted_rank'][i],
        transfer_weights=c['w62_transfer_weights'][i])
    if p is not None:
        a.update(command_speed_mps=np.linalg.norm(tr['command_velocity'][i,:2]),
            apply_s=c['w63_application_time'][i],pending_previous_rad=p['issued'][i-1],issued_rad=p['issued'][i],
            committed_rad=p['committed'][i],applied_rad=p['applied'][i],bias_est_rad=p['bias_est'][i])
    return a

def match(x,i,pool):
    # No signal at the failure endpoint enters selection; match pre-error state at each requested offset.
    a=x['tr'];c=x['c'];speed=np.linalg.norm(a['command_velocity'][i,:2]);t=x['t'][i]
    choices=[]
    for y in pool:
        if y['ref']!=x['ref']:continue
        j=np.flatnonzero(abs(y['t']-t)<=.5000001)
        b=y['tr'];d=y['c']
        sp=np.linalg.norm(b['command_velocity'][j,:2],axis=1)
        ok=((a['phase'][i]==b['phase'][j])&(np.floor(sp/.05)==np.floor(speed/.05))&
            np.all((a['actual_grf'][i,:,2]>=1)==(b['actual_grf'][j,:,2]>=1),axis=1)&
            np.all(c['event_mode'][i]==d['event_mode'][j],axis=1)&
            np.all(c['transfer_support_pair'][i]==d['transfer_support_pair'][j],axis=1)&
            np.all(c['active_wbc_contact'][i]==d['active_wbc_contact'][j],axis=1))
        for k in j[ok]:
            choices.append((x['ticket']['method']!=y['ticket']['method'],abs(y['t'][k]-t),y['key'],int(k)))
    if not choices:return None
    _,_,key,k=min(choices)
    y=next(v for v in pool if v['key']==key)
    width=round((x['ticket']['physical_s']-t)/.002)
    return dict(id=key,sample=now(y,k),delta_to_same_elapsed_z_m=y['tr']['qpos'][k+width,2]-y['tr']['qpos'][k,2])

def factors(x):
    # Frozen mapped commands and logged observation/prediction streams. No fabricated unobserved QP output.
    c=x['c'];p=x['p'];t=x['t'];cfg=x['cfg'];phase=x['tr']['phase'][:len(t)]
    delay=(phase!=0)&bool(cfg['perturbation'].get('command_delay_ticks'))
    m=(t>=x['ticket']['physical_s']-.50000001)
    out={}
    b=np.asarray(cfg['perturbation'].get('position_bias_rad',np.zeros(12)))
    for pred,bias,brake in product([0,1],repeat=3):
        key=f'{pred}{bias}{brake}'
        if pred and np.any(delay) and not cfg['settings']['queue']:
            out[key]=dict(unavailable='No predicted state in recorded no-lookahead stream')
            continue
        q,v=(c['w63_predicted_q'][:,7:],c['w63_predicted_v'][:,6:]) if pred else (x['tr']['qpos'][:len(t),7:],x['tr']['qvel'][:len(t),6:])
        room=np.where(v>0,x['lim'][:,1]-q,q-x['lim'][:,0])
        exposure=brake*np.clip((.04*abs(v)-room)/(.04*abs(v)+1e-12),0,1)
        issued=p['mapped']-bias*p['bias_est']*(phase!=0)[:,None]
        committed=np.where(delay[:,None],np.vstack([issued[0],issued[:-1]]),issued)
        applied=committed+(phase!=0)[:,None]*b
        out[key]=dict(n=int(m.sum()),outside_issue_box=int((margin(issued[m],x['ctrl'])<0).sum()),
                bias_after_queue_inf_rad=inf((applied-np.where(delay[:,None],np.vstack([p['mapped'][0],p['mapped'][:-1]]),p['mapped']))[m]),
                exposure_ticks=int(np.sum(np.any(exposure[m]>0,axis=1))),brake_gradient_inf=inf(.16*exposure[m]*v[m]/.04),
                state_velocity_delta_inf=inf(v[m]-x['tr']['qvel'][:len(t),6:][m]))
    return out

def rv3(name,model):
    raw=JOBS/name;r=read(raw/'result.json');t0=r['query_start_s'];stop=r['query_end_s']
    c=subset(raw/'w55-f','control-*.npz',CF,2);tr=np.load(raw/'trajectory.npz')['control'].astype(float)
    a=subset(raw,'actuation-*.npz',['signal'],2)['signal']
    T=c['time'];idx=np.rint((T-tr[0,0])/.002).astype(int)
    assert inf(tr[idx,0]-T)<2e-6
    f=tr[idx,74:86].reshape(-1,4,3);phys=np.rint((T+.0002-a[0,0])/.0002).astype(int)
    use=T>=stop-.50000001
    assert np.all(phys[use]>=0) and inf(a[phys[use],0]-T[use]-.0002)<2e-6
    # Keep only the in-window rows, so negative chunk-relative indices cannot be consumed.
    tr=tr[idx[use]];c={k:v[use] for k,v in c.items()};f=f[use];T=T[use]
    track=dict(qpos=tr[:,1:20],qvel=tr[:,20:38],torque=a[phys[use],13:25],actual_grf=f,total_ground_force=f.sum(1),
               rpy=Rotation.from_quat(tr[:,[5,6,7,4]]).as_euler('xyz'))
    x=dict(c=c,tr=track,p=None,t=T,mass=model['mass'],lim=model['lim'],torque=model['torque'],slope=model['slope'])
    snap={str(ms):now(x,int(np.argmin(abs(T-(stop-ms*.001))))) for ms in [500,100,20,2]}
    last=sorted((raw/'w55-f').glob('failed-*-A.npz'))
    # Discard wall time, retain all shared physical columns on every final 2 ms tick.
    stamp=hashlib.sha256(tr[:,:110].astype('<f4').tobytes()).hexdigest()
    return dict(query_start_s=t0,absolute_stop_s=stop,query_elapsed_s=stop-t0,code=r['code'],
        source_sha256=sha(raw/'result.json'),trace_sha256=sha(raw/'trajectory.npz'),tail_sha256=stamp,
        category='WBC_hard_infeasible' if last else 'allocation_iteration_limit_matrix_unavailable',
        last_recorded_s=T[-1],matrix_available=bool(last),before_ms=snap,
        min_height_last_500ms_m=track['qpos'][:,2].min(),min_joint_room_rad=margin(track['qpos'][:,7:],model['lim']).min(),
        first_measured_joint_excess_s=first(T,margin(track['qpos'][:,7:],model['lim'])<0),
        last_20ms=dict(time_s=T[-10:],active=c['active_wbc_contact'][-10:],rank=c['w62_weighted_rank'][-10:],
        required_wrench=c['required_wrench'][-10:],feasible_wrench=c['w62_feasible_wrench'][-10:],
        smallest_singular=c['w62_weighted_singular_values'][-10:,-1],iterations=c['w62_allocation_iterations'][-10:]))

def main():
    proofs=read(OUT/'r2-certificates.json')['existing_D2']
    tickets={p.parent.name:read(p) for p in sorted(JOBS.glob('d2-*-e30/receipt.json'))}
    failures=[k for k,v in tickets.items() if not v['passed']]
    assert len(failures)==21
    bykey={};switches={};rv={}
    for case in ['A','B']:
        pool=[d2(k) for k,v in tickets.items() if v['case']==case and v['passed']]
        for y in pool:y['load']=y['cfg']['perturbation'].get('hanging_mass_kg',0.)
        print(case,'references',len(pool),flush=True)
        for key in failures:
            if tickets[key]['case']!=case:continue
            x=d2(key);r=x['ticket'];x['load']=x['cfg']['perturbation'].get('hanging_mass_kg',0.)
            stop=r['physical_s'];tr=x['tr'];t=x['t'];s=tr['time'];c=x['c'];p=x['p']
            before={}
            for ms in [500,100,20,2]:
                i=int(np.argmin(abs(t-(stop-ms*.001))))
                before[str(ms)]=dict(sample=now(x,i),matched_success=match(x,i,pool) if ms!=2 else None)
            category=proofs[key]['verdict'] if key in proofs else ('height_below_0.12m' if r['reason']=='body_fall' else 'invalid_contact')
            phi=np.rad2deg(tr['rpy'][:,0]);room=margin(tr['qpos'][:,7:],x['lim'])
            rawpd=margin(tr['unclipped_pd_request'][:len(t)],x['torque'])
            limit=proofs.get(key,{}).get('solver_clock_s')
            signal=np.load(x['raw']/'physical-000.npz')['physical']; tail=signal[signal[:,0]>=stop-.1000001]
            assert abs(tail[-1,1]-stop)<1e-7
            r2=dict(terminal=category,raw_reason=r['reason'],physical_stop_s=stop,failed_matrix_clock_s=limit,
               case=case,source_sha256=r['native_sha256'],peak_abs_roll_deg=max(abs(phi)),
               terminal_state=dict(z_m=tr['qpos'][-1,2],vz_mps=tr['qvel'][-1,2],roll_pitch_deg=np.rad2deg(tr['rpy'][-1,:2]),
                    last_500Hz_force_diagnostic_s=tr['diagnostic_time'][-1]),
               first_actual_joint_excess_s=first(s,room<0),first_raw_PD_excess_control_s=first(t,rawpd< -1e-8),
               first_raw_PD_excess_5kHz_s=first(signal[:,0],margin(signal[:,49:61],x['torque'])< -1e-8),
               first_unrepresentable_request_s=first(t,margin(p['issued'],x['ctrl'])<0),
               last_100ms_support_minus_weight_N=float(tail[:,44].mean()-9.81*(x['mass']+x['load'])),
               last_100ms_no_foot_load_fraction=float(np.mean(np.max(tail[:,32:42:3],axis=1)<1.)),
               last_100ms_5kHz_count=len(tail),port=x['audit'],before_ms=before)
            bykey[key]=r2
            if not x['cfg']['settings']['transient']:switches[key]=factors(x)
            print(key,category,round(stop,4),[m for m in before if before[m]['matched_success']],flush=True)
        if case=='A':
            for f in sorted(JOBS.glob('rv3-value-*/*/result.json')):
                if read(f).get('reason')=='numerical_iteration_failure':rv[f.parent.relative_to(JOBS).as_posix()]=rv3(f.parent.relative_to(JOBS).as_posix(),pool[0])
            for arm in ['A0C0','A1C0']:
                k='p2-ac-m630804-s63092-A/'+arm;rv[k]=rv3(k,pool[0])
        del pool
    paired={}
    for ms in ['500','100','20']:
        a=[];b=[];dif=[]
        for k,r in bykey.items():
            info=r['before_ms'][ms];q=info['matched_success']
            if q is None:continue
            obs=1000*(r['terminal_state']['z_m']-info['sample']['z_m']);ref=1000*q['delta_to_same_elapsed_z_m']
            a.append(obs);b.append(ref);dif.append(obs-ref)
        paired[ms]=dict(n=len(a),unmatched=21-len(a),failure_dz_mm=stats(a),REFERENCE_dz_mm=stats(b),paired_difference_mm=stats(dif))
    subset_21=[r['tail_sha256'] for r in rv.values() if not r['matrix_available']]
    result=dict(legacy_D2_failures=bykey,stop_counts=dict(Counter(r['terminal'] for r in bykey.values())),
        matched=paired,rv3_and_P2=rv,allocation_tail_110_columns_identical=(len(set(subset_21))==1 and len(subset_21)==3),
        clocks='D2 absolute. WBC row clock can precede application or be 2ms ahead of the observing state. Terminal diagnostic rows do not refresh forces. RV3/P2 trace carries post-step torque from the first 5kHz evaluation after issue. No fabricated after-error observations.',
        matching='Among 25 successful D2 E30s, match parent by W59 contract and actor; same phase, 0.05 m/s commanded speed bin, all event modes, WBC support, observed >=1 N load bits and transfer pair at each anchor within 0.5 s. Prefer same controller then closest clock. Matches may recur. No matching on endpoint or future, no statistical independence claim. Last -2 ms sample is a terminal diagnostic only.',
        conventions='FL FR RL RR low to high bits. Force delivered is total external ground force minus robot and imposed hanging weight. Matched height and paired differences are min/median/max. Margin to WBC friction pyramid uses active planned forces and configured inner-square slope. Empty support has no friction slack. Solver residuals before failure belong to successful ticks only. No archived QP at the failed allocation, no exact earliest onset of joint infeasibility before saved certificate.',
        new_robot_branches=0,additional_QP=0)
    save(OUT/'r2-windows.json',clean(result))
    save(OUT/'r2-factors.json',clean(dict(order=['ahead','bias','brake'],transient=False,settings=8,
        scope='Fixed mapped commands, last 500 ms, no reoptimization. Ahead uses available native row states. Brake reports change to original objective gradient, not counterfactual torque. Bias is replayed at the port with exact simulated feedback. Missing predictions are not supplied by later true states.',
        records=switches,new_QP=0,physics_steps=0)))
    print(paired,'allocation same',result['allocation_tail_110_columns_identical'],flush=True)
if __name__=='__main__':main()
