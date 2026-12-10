"""Recover the original 190 inequalities at the applied and queued WBC ticks. No solver rerun."""
import numpy as np
import mujoco
from p02.common import JOBS, PLAN, OUT, read, require, sha, publish
from w63.next.execution_windows import d2
from w63.next.execution_gate import hard_rows
from w63.next.execution_certificates import row
from w63.next.execution_ports import chunks


def constraints(m, c, mu):
    d=mujoco.MjData(m)
    d.qpos[:]=c['w63_predicted_q']
    d.qvel[:]=c['w63_predicted_v']
    mujoco.mj_fwdPosition(m,d)
    M=np.empty((m.nv,m.nv))
    mujoco.mj_fullM(m,M,d.qM)
    va=m.jnt_dofadr[m.actuator_trnid[:,0]]
    D=np.c_[M,-c['J_contact_force'].reshape(12,m.nv).T]
    h=c['inverse_dynamics_h']
    x=np.r_[c['qacc'],c['force'].ravel()]
    unit=np.eye(len(x))
    J=unit[va]
    force=unit[m.nv:]
    lo,hi=m.actuator_forcerange.T
    A,L,U=[],[],[]
    def add(a,l,u):
        A.append(a)
        L.extend(l)
        U.extend(u)
    add(D[:6],-h[:6],-h[:6])
    add(D[va],lo-h[va],hi-h[va])
    v=c['v_joint']
    ts=c['hold_force_evaluation_offsets_s']
    acc=5*ts+30*ts*(ts+m.opt.timestep)
    for k,t in enumerate(ts):
        lower,upper=(c['torque_lower'],c['torque_upper']) if k==0 else (lo,hi)
        offset=h[va]+60*(ts.mean()-t)*v
        add(D[va]+(acc.mean()-acc[k])*J,lower-offset,upper-offset)
    pyramid=np.array([[1,0,-mu],[-1,0,-mu],[0,1,-mu],[0,-1,-mu]])
    add(np.kron(np.eye(4),pyramid)@force,np.full(16,-np.inf),np.zeros(16))
    on=c['active_wbc_contact'].astype(bool)
    lower=np.zeros((4,3));upper=np.zeros((4,3))
    lower[on,:2]=-np.inf;upper[on,:2]=np.inf
    lower[on,2]=c['preload_normal_lower'][on];upper[on,2]=c['w62_caps_N'][on]
    add(force,lower.ravel(),upper.ravel())
    qfree=c['q_joint']+.002*v
    jl,ju=m.jnt_range[m.actuator_trnid[:,0]].T
    for coeff in (2.e-6,2.2e-6):
        add(J,(jl-qfree)/coeff,(ju-qfree)/coeff)
    A=np.vstack(A);L=np.array(L);U=np.array(U)
    dyn=D@x+h
    err=max(np.max(abs(dyn[:6]-c['dynamics_residual'])),np.max(abs(dyn[va]-c['tau_mean'])))
    require(A.shape==(190,30) and err<1e-7,'reconstructed dynamics differ')
    return A,L,U,x,float(err)


def objective(m, c, cfg, home, A, L, U, x):
    """Rebuild the two queued D2 objectives, retaining braking and corrected drift."""
    d=mujoco.MjData(m)
    d.qpos[:]=c['w63_predicted_q']
    d.qvel[:]=c['w63_predicted_v']
    mujoco.mj_fwdPosition(m,d)
    va=m.jnt_dofadr[m.actuator_trnid[:,0]]
    Jbody=np.zeros((3,m.nv));Jrot=np.zeros_like(Jbody)
    base=m.body('trunk').id
    mujoco.mj_jacSubtreeCom(m,d,Jbody,base)
    mujoco.mj_jacBody(m,d,None,Jrot,base)
    P=np.eye(len(x))*2e-5
    q=np.zeros(len(x))
    def task(mat,target,weight):
        P[:,:]+=2*weight*(mat.T@mat)
        q[:]-=2*weight*(mat.T@target)
    for key,J,weight in [('body',Jbody,'body_weight'),('angular',Jrot,'orientation_weight')]:
        # Use the recorded corrected acceleration, not uncorrected 3.2.3 point drift.
        drift=c[key+'_acceleration_achieved']-J@c['qacc']
        task(np.c_[J,np.zeros((3,12))],c[key+'_acceleration_reference']-drift,cfg[weight])
    acc_error=[]
    for i,leg in enumerate(('FL','FR','RL','RR')):
        J=np.empty((3,m.nv))
        if c['foot_task_is_contact'][i]:
            J=c['J_rolling'][i]
        else:
            mujoco.mj_jacGeom(m,d,J,None,m.geom(leg).id)
        mode=c['mode'][i]
        weight=0. if mode==5 else cfg['swing_weight' if mode==0 else 'stance_weight']
        acc_error.append(np.max(abs(J@c['qacc']+c['feet_Jdotv'][i]-c['feet_acceleration_achieved'][i])))
        task(np.c_[J,np.zeros((3,12))],c['feet_acceleration_reference'][i]-c['feet_Jdotv'][i],weight)
    v=c['v_joint'];pos=c['q_joint']
    task(np.eye(len(x))[va],cfg['posture_kp']*(home-pos)-cfg['posture_kd']*v,cfg['posture_weight'])
    task(np.eye(len(x))[m.nv:],c['redistributed_force_target'].ravel(),cfg['force_weight'])
    limits=m.jnt_range[m.actuator_trnid[:,0]]
    room=np.where(v>0,limits[:,1]-pos,pos-limits[:,0])
    brake=.08*np.clip((.040*abs(v)-room)/(.040*abs(v)+1e-12),0.,1.)
    P[va,va]+=2*brake
    q[va]+=2*brake*v/.040
    # Both archived charts have zero active contacts. Force identities fix all
    # 12 forces, so their redundant zero-friction rows can take zero duals.
    require(not np.any(c['active_wbc_contact']),'different contact chart')
    y=A@x
    active=(L==U)|(np.minimum(U-y,y-L)<1e-7)
    active[138:154]=False
    dual=np.zeros(len(y))
    dual[active]=np.linalg.lstsq(A[active].T,-(P@x+q),rcond=None)[0]
    residual=float(abs(P@x+q+A.T@dual).max())
    selected=np.flatnonzero(active & (L!=U))
    side=np.where(dual[selected]>0,U[selected],L[selected])
    comp=float(np.max(abs(dual[selected]*(y[selected]-side)),initial=0.))
    return P,q,dual,dict(projected_stationarity_inf=residual,complementarity_inf=comp,
        foot_acceleration_error=float(max(acc_error)),active_inequalities=selected.tolist(),
        braking_joints=np.flatnonzero(brake).tolist())


def main():
    key=PLAN['combined_B']
    d=d2(key)
    raw=d['raw']; ticket=d['ticket']; tr=d['tr']; port=d['p']
    from pathlib import Path
    native=read(Path(ticket['native_result']))
    require(native['source_commit']==PLAN['combined_B_runtime'] and ticket['reason']=='body_fall','source')
    bad=np.flatnonzero((tr['qpos'][:,2]<.12)|(np.abs(tr['rpy'][:,:2]).max(1)>1.2))
    k=int(bad[0])
    require(k==len(tr['time'])-1==len(d['t']),'terminal boundary')
    uid=k-1
    # The controller's last proposal is still queued. Which earlier row was applied?
    origin=np.flatnonzero(np.isclose(d['c']['w63_application_time'],port['time'][uid],rtol=0,atol=1e-8))
    require(len(origin)==1,'unique applied proposal')
    applied=int(origin[0])
    require(np.array_equal(port['issued'][applied],port['committed'][uid]),'wrong queue predecessor')
    parts=[a for a in native['chunks'] if a['stream']=='physical']
    samples=[]
    for a in parts:
        p=raw/Path(a['path']).name
        require(sha(p)==a['sha256'],'physical digest')
        with np.load(p) as z:
            samples.append(z['physical'])
    physical=np.concatenate(samples)
    require(len(physical)==ticket['physics_steps'] and abs(physical[-1,1]-ticket['physical_s'])<1e-7,'physical clock')
    m=mujoco.MjModel.from_binary_path(str(raw/'model.mjb'))
    checked=hard_rows(raw,m)
    cfg=read(raw/'w55-f/manifest.json')['config']['wbc']
    home=tr['qpos'][0,m.jnt_qposadr[m.actuator_trnid[:,0]]]
    fields=('mode feet_acceleration_reference feet_acceleration_achieved feet_Jdotv foot_task_is_contact J_rolling '
            'body_acceleration_reference angular_acceleration_reference body_acceleration_achieved angular_acceleration_achieved '
            'redistributed_force_target qacc force J_contact_force q_joint v_joint inverse_dynamics_h dynamics_residual tau_mean '
            'w63_predicted_q w63_predicted_v w63_observation_time w63_application_time torque_lower torque_upper '
            'active_wbc_contact preload_normal_lower w62_caps_N hold_force_evaluation_offsets_s solver_status '
            'solver_primal_residual solver_dual_residual measured_grf planned_contact w63_measured_contact')
    data=chunks(raw/'w55-f','control-*.npz',fields.split())
    arrays={};rows=[]
    for label,idx in [('applied',applied),('queued',uid)]:
        c={name:value[idx] for name,value in data.items()}
        A,L,U,x,err=constraints(m,c,d['slope'])
        y=A@x
        violation=abs(y-np.clip(y,L,U));i=int(np.argmax(violation))
        P,q,dual,check=objective(m,c,cfg,home,A,L,U,x)
        record=dict(A=A,P=P,q=q,lower=L,upper=U,x=x,reconstructed_dual=dual,**c)
        record.update({'port_'+name:values[idx] for name,values in port.items()})
        arrays.update({label+'_'+name:value for name,value in record.items()})
        rows.append(dict(stage=label,objective_check=check,observation_s=float(d['t'][idx]),planned_application_s=float(c['w63_application_time']),
            status=int(c['solver_status']),dynamics_crosscheck_inf=err,largest_primal_error=float(violation[i]),
            worst_row=row(i),active=c['active_wbc_contact'].tolist(),measured=c['w63_measured_contact'].tolist(),
            forecast_body_z_m=float(c['w63_predicted_q'][2]),planned_Fz_N=c['force'][:,2].tolist()))
    # Keep the loss-of-support interval on the observation clock. Compare the
    # predicted active set to measured support without equating the two clocks.
    t=d['t']
    active=d['c']['active_wbc_contact']
    last_pair=int(np.flatnonzero(active.sum(1)>=2)[-1])
    begin=last_pair+1
    tail=physical[:,0]>=t[begin]-1.e-8
    final_force=physical[tail,32:42:3]
    last100=slice(max(0,len(t)-100),None)
    for field in ('w63_observation_time','w63_application_time','active_wbc_contact',
                'w63_measured_contact','planned_contact','measured_grf','force','w63_predicted_q'):
        arrays['tail_'+field]=d['c'][field][last100]
    arrays['tail_physical_200ms']=physical[-1000:]
    arrays['tail_observed_qpos']=tr['qpos'][-101:-1]
    OUT.mkdir(parents=True,exist_ok=True)
    f=OUT/'combined-B-first-failure.npz'
    np.savez_compressed(f,**arrays,physical_last_hold=physical[-10:],state_time=tr['time'][-3:],
                         qpos=tr['qpos'][-3:],qvel=tr['qvel'][-3:],rpy=tr['rpy'][-3:])
    summary=dict(job=key,first_failed_s=float(tr['time'][k]),previous_z_m=float(tr['qpos'][k-1,2]),
        terminal_z_m=float(tr['qpos'][k,2]),max_abs_terminal_roll_pitch_rad=float(abs(tr['rpy'][k,:2]).max()),
        z_limit_m=.12,height_failed=bool(tr['qpos'][k,2]<.12),attitude_failed=bool(abs(tr['rpy'][k,:2]).max()>1.2),
        controller_ticks=checked['samples'],hard_rows=checked['rows'],bad_ticks=checked['bad_ticks'],
        submitted_s=float(d['t'][applied]),applied_s=float(port['time'][uid]),unapplied_at_stop_s=float(d['t'][uid]),
        last_two_active_observation_s=float(t[last_pair]),tail_start_observation_s=float(t[begin]),
        tail_control_rows=len(t)-begin,tail_zero_active_rows=int((~active[begin:].any(1)).sum()),
        tail_physical_steps=int(tail.sum()),tail_no_leg_above_1N_steps=int((final_force.max(1)<1.).sum()),
        tail_impulse_by_leg_Ns=(.0002*final_force.sum(0)).tolist(),
        final_hold_vertical_impulse_Ns=(physical[-10:,32:42:3].sum(0)*.0002).tolist())
    refs=[raw/'model.mjb',raw/'trajectory.npz',raw/'w55-f/manifest.json',*sorted((raw/'w55-f').glob('control-*.npz')),
          *sorted((raw/'w55-f').glob('w63-port-*.npz'))]
    publish('combined-B',__file__,summary=summary,certified_controls=checked,clocks=d['audit'],records=rows,
        source_runtime=native['source_commit'],receipt_sha256=sha(JOBS/key/'receipt.json'),native_sha256=ticket['native_sha256'],
        input_sha256={str(p.relative_to(raw)):sha(p) for p in refs},physical_sha256=[a['sha256'] for a in parts],
        raw_arrays_sha256=sha(f),physical_columns=native['physical_columns'],
        scope='Archived D2 both B. Reconstructed constraint matrices and bounds, no new QP or physics. P and q reconstructed from archived task references, achieved accelerations and predicted state. Dual recovered by active-row least squares. These are not original solver dumps. Terminal pose is a post-step observation. The last diagnostic was held and is not a new command.')


if __name__=='__main__':
    main()
