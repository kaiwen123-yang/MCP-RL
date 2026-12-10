"""Original 190 hard rows and fixed-input causal port replay, no world fork or optimization."""
from pathlib import Path
import numpy as np
import mujoco
from w63.next.execution_certificates import ROOT, OUT, JOBS, read, save, sha, stamp
from w63.next.execution_ports import chunks, margin, inf
from w63.next.execution_bias import bias_command, estimate_bias
from w63.next.execution_limited import admissible

def hard_rows(raw,m):
    rec=raw/'w55-f'
    cfg=read(rec/'manifest.json')['config']
    c=chunks(rec,'control-*.npz',('time dynamics_residual inverse_dynamics_h tau_mean predicted_hold_torque '
        'torque_lower torque_upper v_joint q_joint force active_wbc_contact preload_normal_lower w62_caps_N qacc solver_status').split())
    h=c['inverse_dynamics_h'];v=c['v_joint'];q=c['q_joint'];a=c['qacc'][:,6:]
    f=c['force'];on=c['active_wbc_contact'];mu=cfg['force_pyramid_slope'];n=len(v)
    # Construct original A*x, low and high in the original order, from native WBC buffers.
    y=[];lo=[];hi=[]
    def add(x,l,u):
        y.append(x);lo.append(np.broadcast_to(l,x.shape));hi.append(np.broadcast_to(u,x.shape))
    add(c['dynamics_residual']-h[:,:6],-h[:,:6],-h[:,:6])
    low,high=m.actuator_forcerange.T
    add(c['tau_mean']-h[:,6:],low-h[:,6:],high-h[:,6:])
    for k in range(10):
        hk=h[:,6:]+60*(.0009-.0002*k)*v
        lb,ub=(c['torque_lower'],c['torque_upper']) if k==0 else (low,high)
        add(c['predicted_hold_torque'][:,k]-hk,lb-hk,ub-hk)
    cone=np.stack([f[:,:,0],-f[:,:,0],f[:,:,1],-f[:,:,1]],axis=2)-mu*f[:,:,2,None]
    add(cone.reshape(n,16),-np.inf,0.)
    lower=np.where(on[:,:,None],-np.inf,np.zeros_like(f))
    upper=np.where(on[:,:,None],np.inf,np.zeros_like(f))
    lower[:,:,2]=np.where(on,c['preload_normal_lower'],0.)
    upper[:,:,2]=np.where(on,c['w62_caps_N'],0.)
    add(f.reshape(n,12),lower.reshape(n,12),upper.reshape(n,12))
    jl,ju=m.jnt_range[m.actuator_trnid[:,0]].T
    free=q+.002*v
    for coeff in (2.e-6,2.2e-6):add(a,(jl-free)/coeff,(ju-free)/coeff)
    Y,L,U=map(np.hstack,(y,lo,hi));assert Y.shape==(n,190)
    projected=np.clip(Y,L,U);scale=np.maximum(abs(Y).max(1),abs(projected).max(1))
    tolerance=(cfg['qp']['eps_abs']+cfg['qp']['eps_rel']*scale)*np.where(c['solver_status']==2,10.,1.)
    ratio=abs(Y-projected)/tolerance[:,None]
    bad=np.flatnonzero(np.any(ratio>1.,axis=1)|~np.isin(c['solver_status'],[1,2]))
    return dict(rows=n*190,samples=n,bad_ticks=len(bad),max_native_tolerance_fraction=float(ratio.max()),
        worst_row=int(np.unravel_index(np.argmax(ratio),ratio.shape)[1]),first_bad_s=float(c['time'][bad[0]]) if len(bad) else None)

def exchange(raw,m,spec):
    port=chunks(raw/'w55-f','w63-port-*.npz',['time','mapped','applied'])
    t=port['time'];phase=np.load(raw/'trajectory.npz')['phase'][:len(t)]
    bias=np.array(spec['position_bias_rad'])
    pending=applied=last=None
    proposed=[];applied_log=[];unknown=[]
    for i,(mapped,p) in enumerate(zip(port['mapped'],phase)):
        initial=p==0
        b=np.zeros(12) if last is None else estimate_bias(applied,last)
        issued=bias_command(mapped,b,initial)
        if not admissible(issued,m.actuator_ctrlrange):raise ValueError('Input not realizable on gate trajectory')
        last=issued if initial else pending
        pending=issued.copy()
        applied=last+(0. if initial else bias)
        proposed.append(issued);applied_log.append(applied)
    delta=np.asarray(applied_log)-port['applied']; bad=np.flatnonzero(np.max(abs(delta),axis=1)>1e-12)
    # 5 kHz replay holds the archived state and adds only 60*(new-old command) to the PD request.
    original=np.load(raw/'physical-000.npz')['physical']
    pd=original[:,49:61]+60*delta[np.rint(original[:,0]/.0002).astype(int)//10]
    return dict(ticks=len(t),physical_input_rows=len(pd),first_perturbed_s=float(t[np.flatnonzero(phase!=0)[0]]),
        difference_ticks=t[bad].tolist(),issued_slack_rad=float(margin(np.array(proposed),m.actuator_ctrlrange).min()),
        applied_slack_rad=float(margin(np.array(applied_log),m.actuator_ctrlrange).min()),
        unclipped_PD_slack_Nm=float(margin(pd,m.actuator_forcerange).min()),
        max_after_two_ticks_rad=inf(delta[np.flatnonzero(phase!=0)[0]+2:]))

def main():
    ports=read(OUT/'r2-port-equivalence.json');rows=ports['records']
    assert ports['registration']['controller_sha256']==sha(ROOT/'scripts/w63/next/execution_bias.py')
    settings=read(ROOT/'experiments/terrain_memory/w62/d-dynamics.json')['disturbances']
    independent={};reuse={};eligible=[]
    for key,r in rows.items():
        if not r['candidate_same_on_input']:continue
        rec=read(JOBS/key/'receipt.json');raw=Path(rec['raw']);m=mujoco.MjModel.from_binary_path(str(raw/'model.mjb'))
        result=hard_rows(raw,m)
        valid=bool(rec['passed'] and result['bad_ticks']==0 and max(r['ports_and_substep_max_excess'].values())<=0
                   and r['original_episode_max_joint_limit_excess_rad']==0)
        reuse[key]=dict(result,passed=valid,source_sha256=r['native_sha256'])
        if r['dist']=='delay-only':
            independent[r['case']]={dist:exchange(raw,m,settings[dist]) for dist in ('delay-bias','combined')}
    for case in ('A','B'):
        deps=[f'd2-{method}-{d}-{case.lower()}-e30' for method,d in [('queue','nominal'),('base','delay-only'),('queue','bias-only')]]
        replay=independent[case]['delay-bias']
        if all(reuse[k]['passed'] for k in deps) and replay['unclipped_PD_slack_Nm']>=0 and replay['applied_slack_rad']>=0 and replay['max_after_two_ticks_rad']<1e-12:
            eligible.append('delay-bias-'+case)
    load=read(JOBS/'d-base-load-b-e30/receipt.json');file=Path(load['original'])
    assert sha(file)==load['original_sha256'] and not load['passed']
    other=read(file)
    limits={}
    for key in rows:
        if 'queue-delay-bias-' not in key:continue
        r=read(JOBS/key/'receipt.json');raw=Path(r['raw']);m=mujoco.MjModel.from_binary_path(str(raw/'model.mjb'))
        port=chunks(raw/'w55-f','w63-port-*.npz',['time','issued'])
        blocked=margin(port['issued'],m.actuator_ctrlrange)<0.
        limits[key]=dict(outside_original_box=int(blocked.sum()),first_s=float(port['time'][blocked][0]),
            maximum_excess_rad=float(-margin(port['issued'],m.actuator_ctrlrange).min()))
    result=dict(at=stamp(),protocol='s1-w63-next-evidence-v2',stage='A',source='631a7ea2d8510926c748c2aac168bbe263e1ef3f',
        candidate='bias only, stop on unrepresentable issue. No prediction, no braking, no transient.',
        controller_hashes={f:sha(ROOT/'scripts/w63/next'/f) for f in ['execution_bias.py','execution_limited.py']},
        original_rows='Each native signed WBC solution is checked against 190 original rows, including 10 held torque boundaries, friction pyramid, inactive force rows, preload, material caps and both reach constraints. Same original solver tolerance and accepted statuses.',
        reused_E30=reuse,ports_sha256=sha(OUT/'r2-port-equivalence.json'),independent_delay_only_carrier=independent,
        limitation='Only fixed-input command perturbation. The first two delayed ticks have uncompensated bias. Input is not a new physical qualification. A new closed loop may diverge immediately.',
        rejected_off_policy_queue_tail=limits,old_base_load_B=dict(source=load['job'],source_sha256=load['original_sha256'],
            passed=False,physical_s=other['simulation_s'],reason=load['reason'],disposition='No delay or bias, base method, same dynamics and WBC. No new treatment. Retain failure and block combined B.'),
        eligible_first_pair=eligible,conditional={'combined-A':'same case delay-bias passed and fixed input original bounds passed'},
        not_admitted=['combined-B','E60','E300','E600'],new_robot_branches=0,new_physics_steps=0,new_QP=0)
    save(OUT/'r2-gate.json',result)
    print('eligible',eligible,'reuse',reuse,'port',independent,flush=True)

if __name__=='__main__':main()
