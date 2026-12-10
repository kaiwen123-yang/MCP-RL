"""Offline, no physics. Validate the one causal candidate against recorded E30 inputs."""
import os, json, hashlib, sys
from pathlib import Path
import numpy as np
import mujoco
from w63.next.execution_certificates import ROOT,OUT,JOBS,SCRATCH,sha,stamp,save,read
from w63.next.execution_bias import bias_command,estimate_bias

def chunks(root,pattern,fields):
    rows=[]
    for path in sorted(root.glob(pattern)):
        with np.load(path) as z:
            rows.append({k:z[k] for k in fields})
    return {k:np.concatenate([a[k] for a in rows]) for k in fields}

def inf(a):
    return float(np.max(abs(a),initial=0.))

def first(t,mask):
    matches=np.flatnonzero(mask)
    return None if not len(matches) else float(t[matches[0]])

def margin(a,limits):
    return np.minimum(a-limits[:,0],limits[:,1]-a).min(axis=-1)

def evaluate(key):
    ticket=read(JOBS/key/'receipt.json')
    contract=JOBS/key/'execution-contract.json'
    assert sha(contract)==ticket['contract_sha256']
    conf=read(contract)
    assert all(sha(ROOT/f)==v for f,v in conf['w57_execution_sources'].items())
    path=Path(ticket['raw']); rec=path/'w55-f'
    native=Path(ticket['native_result']); assert sha(native)==ticket['native_sha256']
    meta=read(native); m=mujoco.MjModel.from_binary_path(str(path/'model.mjb'))
    ids=m.actuator_trnid[:,0]; rng=m.jnt_range[ids]
    port=chunks(rec,'w63-port-*.npz','time mapped issued committed applied bias_est'.split())
    control=chunks(rec,'control-*.npz',('time w63_observation_time w63_application_time w63_row_state_time w63_observed_q w63_observed_v '
        'mapped_u v_joint q_joint qacc force dynamics_residual predicted_hold_torque tau_start tau_mean preload_normal_lower '
        'w62_caps_N active_wbc_contact solver_status').split())
    t=port['time']; n=len(t)
    with np.load(path/'trajectory.npz') as tr:
        assert inf(t-tr['time'][:n])<1e-8 and inf(port['applied']-tr['q_target'][:n])<1e-12
        phase=tr['phase'][:n]
        assert inf(tr['qpos'][:n]-control['w63_observed_q'])<1e-9 and inf(tr['qvel'][:n]-control['w63_observed_v'])<1e-9
    cfg=conf['w63']; delayed=(phase!=0)&bool(cfg['perturbation'].get('command_delay_ticks',0))
    physical_bias=(phase!=0)[:,None]*np.asarray(cfg['perturbation'].get('position_bias_rad',np.zeros(12)))
    assert inf(t-control['w63_observation_time'])<1e-9 and inf(t+.002*delayed-control['w63_application_time'])<1e-9
    pending=np.vstack([port['issued'][0],port['issued'][:-1]])
    prior=np.vstack([np.zeros(12),estimate_bias(port['applied'][:-1],port['committed'][:-1])])
    mapped=port['mapped']; issued=np.array([bias_command(u,b,p==0) for u,b,p in zip(mapped,prior,phase)])
    historical_issued=issued if cfg['settings']['queue'] else mapped
    checks=dict(mapped=inf(mapped-control['mapped_u']),issued=inf(port['issued']-historical_issued),
        committed=inf(port['committed']-np.where(delayed[:,None],pending,port['issued'])),
        applied=inf(port['applied']-port['committed']-physical_bias),bias_est=inf(prior-port['bias_est']))
    assert max(checks.values())<1.e-12
    v=control['v_joint'];q=control['q_joint']
    room=np.where(v>0,rng[:,1]-q,q-rng[:,0])
    brake_on=np.any(.040*abs(v)>room,axis=1)&cfg['settings']['queue']
    prediction_on=delayed&cfg['settings']['queue']
    changed=brake_on|prediction_on|np.any(issued!=port['issued'],axis=1)
    same=not np.any(changed) and not cfg['settings']['transient']
    f=control['force']; air=~control['active_wbc_contact']
    mu=read(rec/'manifest.json')['config']['force_pyramid_slope']
    reached=q+.002*v;acc=control['qacc'][:,6:]
    hard=dict(base_eq=inf(control['dynamics_residual']),air_force_N=inf(f[air]),
        control_rad=float(-min(margin(mapped,m.actuator_ctrlrange))),
        held_torque_Nm=float(-margin(control['predicted_hold_torque'],m.actuator_forcerange).min()),
        total_torque_Nm=float(-margin(control['tau_mean'],m.actuator_forcerange).min()),
        continuous_reach_rad=float(-margin(reached+2e-6*acc,rng).min()),
        discrete_reach_rad=float(-margin(reached+2.2e-6*acc,rng).min()),
        friction_N=float(np.max(abs(f[:,:,:2])-mu*f[:,:,2,None])),
        preload_N=float(np.max(control['preload_normal_lower']-f[:,:,2])),
        cap_N=float(np.max(f[:,:,2]-control['w62_caps_N'])))
    substeps=0;raw_pd=-np.inf;applied_tau=-np.inf
    for member in meta['chunks']:
        if member['stream']!='physical':continue
        p=path/Path(member['path']).name
        assert sha(p)==member['sha256']
        with np.load(p) as z:a=z['physical']
        substeps+=len(a)
        raw_pd=max(raw_pd,float(-margin(a[:,49:61],m.actuator_forcerange).min()))
        applied_tau=max(applied_tau,float(-margin(a[:,2:14],m.actuator_forcerange).min()))
    assert substeps==ticket['physics_steps']
    cert=dict(issued_control_rad=float(-margin(issued,m.actuator_ctrlrange).min()),
              applied_control_rad=float(-margin(port['applied'],m.actuator_ctrlrange).min()),
              applied_torque_Nm=applied_tau,unclipped_PD_Nm=raw_pd)
    return dict(source=key,case=ticket['case'],dist=ticket['disturbance'],original_pass=ticket['passed'],
        source_contract_sha256=sha(contract),native_sha256=sha(native),source_trajectory_sha256=sha(path/'trajectory.npz'),
        source_model_sha256=sha(path/'model.mjb'),checked_source_files=len(conf['w57_execution_sources']),
        control_rows=n,physical_rows=substeps,port_max_abs_error_rad=checks,delay_ticks=int(delayed.sum()),
        candidate_same_on_input=same,first_candidate_change_s=first(t,changed),
        first_brake_exposure_s=first(t,brake_on),first_prediction_s=first(t,prediction_on),
        count_brake=int(brake_on.sum()),count_prediction=int(prediction_on.sum()),
        count_issue_changes=int(np.any(issued!=port['issued'],axis=1).sum()),
        solver_status_values=np.unique(control['solver_status']).tolist(),original_max_excess=hard,
        ports_and_substep_max_excess=cert,original_episode_max_joint_limit_excess_rad=meta['max_joint_limit_excess_rad'],
        original_stage=ticket['stage_status'],authority='pre-change candidate and historical inputs coincide' if same else
        'open-loop comparison of recorded inputs only. No counterfactual state or later controller outputs inferred.')

def main():
    keys=['d2-'+method+'-'+perturb+'-'+case+'-e30' for method,perturb,cases in [
      ('queue','nominal','ab'),('base','delay-only','ab'),('queue','bias-only','ab'),
      ('queue','friction','b'),('queue','load','b'),('base','bias-only','ab'),('queue','delay-bias','ab'),
      ('queue','combined','ab')] for case in cases]
    plan=dict(candidate='lag_one_telemetry_bias_only',queue_prediction=False,braking=False,transient=False,
      aggregate_key='R2-A-ports-1',sources=keys,controller_sha256=sha(ROOT/'scripts/w63/next/execution_bias.py'))
    rec=SCRATCH/'r2-candidate.json'
    if not rec.exists():save(rec,dict(plan,at=stamp()))
    assert read(rec)['controller_sha256']==plan['controller_sha256']
    rows={}
    for key in keys:
        rows[key]=r=evaluate(key)
        print(key,r['candidate_same_on_input'],r['count_brake'],r['count_prediction'],r['count_issue_changes'],
              max(r['original_max_excess'].values()),r['ports_and_substep_max_excess'],flush=True)
    save(OUT/'r2-port-equivalence.json',dict(registration=read(rec),records=rows,physics_steps=0,QP_solves=0,
        note='Original hard rows are unchanged. Negative excess is slack. Controller is the same as unbraked D2 base. The base with zero bias and the queue variant with no delay and never-active braking have identical inputs by induction, only where verified. Final WBC aborts have no successful command for their failed tick.'))
if __name__=='__main__': main()
