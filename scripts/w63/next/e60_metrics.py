"""Native absolute joint work from held-command PD telemetry and MuJoCo semi-implicit Euler."""
from pathlib import Path
import numpy as np, mujoco, json
from w63.next.registry import ROOT,OUT,sha,read,now,write
from w63.next.execution_gate import hard_rows
from w63.next.execution_ports import chunks,inf
from w63.next.reconcile import RT
def metrics(p):
    item=read(p/'receipt.json');result=Path(item['native_result']);raw=Path(item['raw'])
    assert sha(result)==item['native_sha256'] and sha(p/'execution-contract.json')==item['contract_sha256']
    n=read(result);cfg=read(p/'execution-contract.json')['w63']
    assert n['source_commit']==item['source_commit'] and item['build']==read(RT/'work/w63/jobs'/item['predecessor']/'receipt.json')['build']
    m=mujoco.MjModel.from_binary_path(str(raw/'model.mjb')); dt=float(m.opt.timestep)
    assert dt==.0002 and m.opt.integrator==mujoco.mjtIntegrator.mjINT_EULER
    qid=m.jnt_qposadr[m.actuator_trnid[:,0]];vid=m.jnt_dofadr[m.actuator_trnid[:,0]]
    with np.load(raw/'trajectory.npz') as z:
        t=z['time'];q=z['qpos'];v=z['qvel'];act=z['q_target'];phase=z['phase'];rpy=z['rpy'];feedback=z['feedback_s']
    port=chunks(raw/'w55-f','w63-port-*.npz','time mapped issued committed applied bias_est'.split())
    count=len(port['time']);assert inf(port['time']-t[:count])<1e-8 and inf(port['applied']-act[:count])<1e-12
    move=phase[:count,None]!=0
    estimate=np.vstack([np.zeros(12),port['applied'][:-1]-port['committed'][:-1]])
    previous=np.vstack([port['issued'][0],port['issued'][:-1]])
    errors=dict(estimate=inf(estimate-port['bias_est']),issued=inf(port['mapped']-move*estimate-port['issued']),
        pending=inf(port['committed']-np.where(move,previous,port['issued'])),applied=inf(port['applied']-port['committed']-move*np.array(cfg['perturbation']['position_bias_rad'])))
    assert max(errors.values())<1.e-12
    cert=hard_rows(raw,m)
    data=[]
    for f in n['chunks']:
        if f['stream']!='physical':continue
        z=Path(f['path'])
        assert z.resolve()==raw/z.name and sha(z)==f['sha256']
        with np.load(z) as pack:data.append(pack['physical'])
    a=np.concatenate(data);del data
    assert len(a)==n['physical_samples']==item['physics_steps'] and len(a)==10*(len(t)-1)
    assert inf(a[::10,0]-t[:-1])<1.e-8 and inf(a[9::10,1]-t[1:])<1.e-8
    assert n['physical_columns'][49]=='unclipped_pd_request_0' and n['physical_columns'][14]=='actuator_force_0'
    initial=q[:-1,qid].copy();u=act[:-1];pd=a[:,49:61].reshape(-1,10,12)
    start_err=inf(60*(u-initial)-5*v[:-1,vid]-pd[:,0])
    velocity=np.empty_like(pd)
    for i in range(9):
        velocity[:,i]=(60*(u-initial)-pd[:,i+1])/(5+60*dt)
        initial+=dt*velocity[:,i]
    velocity[:,9]=v[1:,vid]
    err=inf(initial+dt*velocity[:,9]-q[1:,qid])
    assert err<1e-10 and start_err<1e-8
    work=np.abs(velocity.reshape(-1,12)*a[:,14:26])*dt
    tick=work.reshape(-1,10,12).sum((1,2));xy=np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)
    def section(i,j):
        k=(t[:-1]>=i-1e-8)&(t[:-1]<j-1e-8)
        return dict(abs_J=float(tick[k].sum()),distance_m=float(xy[k].sum()),control_intervals=int(k.sum()))
    segments={}
    for i,r in enumerate(n['transitions']):
        stop=n['transitions'][i+1]['time_s'] if i+1<len(n['transitions']) else n['simulation_s']
        segments[r['phase']]=section(r['time_s'],stop)
    assert abs(sum(x['abs_J'] for x in segments.values())-work.sum())<1e-6
    f=a[:,32:42:3];mask=f>=1;vfoot=np.linalg.norm(a[:,73:85].reshape(-1,4,3)[:,:,:2],axis=2)
    events=[]
    for leg in range(4):
        up=np.flatnonzero(np.diff(mask[:,leg].astype('i1'))==1)+1
        for k in up:
            if k>=200 and k+100<=len(f) and not mask[k-200:k,leg].any():
                events.append(float(f[k:k+100,leg].sum()*dt))
    complete=n['first_completion_s'];pre=section(0.,complete) if complete else None
    return dict(job=p.name,case=item['case'],disturbance=item['disturbance'],source=item['source_commit'],predecessor=item['predecessor'],
        contract_sha256=item['contract_sha256'],native_sha256=item['native_sha256'],trace_sha256=sha(raw/'trajectory.npz'),
        steps=len(a),passed=item['passed'],reason=item['reason'],wall_s=n['wall_s'],simulation_s=n['simulation_s'],first_complete_s=complete,
        legal_traversal=n['stage_progress']['legal_material_roundtrips'],max_x_m=n['max_x_m'],final_home_error_m=n['final_origin_distance_m'],
        minimum_z_m=float(q[:,2].min()),maximum_absolute_rp_deg=np.rad2deg(abs(rpy[:,:2]).max(axis=0)).tolist(),
        max_joint_excess_rad=n['max_joint_limit_excess_rad'],max_strain=n['material']['max_abs_principal_strain'],domain_exit=n['material']['domain_exit'],
        abs_work_J=float(work.sum()),per_joint_abs_J=work.sum(axis=0).tolist(),until_first_complete=pre,
        work_per_m_to_first_complete=pre['abs_J']/pre['distance_m'] if pre else None,phases=segments,
        peak_Fz_N=float(f.max()),foot_center_tangential_m_per_loaded_foot_s=float(vfoot[mask].mean()),
        first_20ms_impulse_Ns_after_40ms_unloaded=dict(n=len(events),median=float(np.median(events)),maximum=max(events)),
        signed_queue_error_inf_rad=errors,original_rows=cert,position_reconstruction_inf_rad=err,pd_reference_error_inf=start_err,
        observer_controller_ms=n['timing']['feedback'],actual_wall_to_sim_ratio=n['wall_s']/n['simulation_s'])
def run():
    rows=[]
    for p in sorted((RT/'work/w63/jobs').glob('next-bplus-*/receipt.json')):
        r=metrics(p.parent);rows.append(r)
        print(now(),r['job'],r['first_complete_s'],r['abs_work_J'],r['until_first_complete'],r['original_rows'],flush=True)
    note=dict(at=now(),schema='S1-W63-E60-native-endpoints',jobs=rows,
        method='5 kHz absolute work, sum_j |actuator_force_j * post_step_joint_velocity_j| dt. Each 2ms interval uses recorded q and applied command. From raw PD demand at the next sample, v_next=(60*(command-q)-pd_next)/(5+60*dt), q_next=q+dt*v_next. Last substep uses logged 500Hz endpoint velocity. Reconstructed positions checked at every endpoint. No rerun.',
        limits='Return-to-completion and full 60s costs separate. Tangential velocity includes rolling. Feedback timings are D57 wall times. No inference of battery consumption, material-history benefit, combined B or hardware qualification.',
        matched_nominal='Prior D2 nominal A/B E60 already passed. No new input treatment without delay or bias. These retain their original version and are not credited as fresh bias-port trials.',
        physical_steps_added_by_analysis=0,new_QP=0)
    write(ROOT/'work/auto/e60-native.json',note)
if __name__=='__main__':run()
