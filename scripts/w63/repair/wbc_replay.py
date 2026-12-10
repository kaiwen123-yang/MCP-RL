"""Archived source qualification only. No full-world step or repeat of a signed solve."""
from pathlib import Path
import hashlib, json, os
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import mujoco
from w63.repair.wbc import closing_speed,task_direction,step_fraction,row_check,TRANSFER_S,ACC,MEAN_ACC,HOLD_TIMES
from w63.next.execution_certificates import ROOT,JOBS,OUT,read,save,sha
from w63.next.execution_ports import chunks

NEW=ROOT.parent/'MCP-RL-w63-auto-runtime/work/w63/jobs'
XML=ROOT.parent/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'
REG=OUT/'repair-wbc-registration.json'
DIR=ROOT/'work/repair/wbc'
FILES='time q_joint v_joint qacc force inverse_dynamics_h J_contact_force active_wbc_contact preload_normal_lower w62_caps_N torque_lower torque_upper tau_start tau_mean dynamics_residual predicted_hold_torque mapped_u solver_status'.split()
PARENTS={'630802-s63091':2,'630803-s63092':2,'630804-s63091':0,'630804-s63092':0}
def dig(*parts):
    h=hashlib.sha256()
    for a in parts:h.update(np.ascontiguousarray(a,dtype='<f8').tobytes())
    return h.hexdigest()
def when():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def inputs():
    old=[JOBS/f'rv3-value-m{s}-A'/f'{h}-{mode}' for s,mode in PARENTS.items() for h in ('loaded','fresh')]
    return old+[p/(h+'-0') for p in sorted(NEW.glob('next-b1-timed-*-A')) for h in ('loaded','fresh')]

def preflight():
    plan=dict(at=when(),source='b5bdfcf56b361b2661f47e962679386276d13de5',candidate_sha256=sha(Path(__file__).with_name('wbc.py')),
        analytic_rule='For every unique already solved pre-failure tick with positive outward excess over 50 ms, one 18 by 18 inertial linear map and one bounded scalar interval intersection. No primary QP, LP, ADMM, robotic step or repeated certificate solve.',
        admission='Require actual inward command and inward joint-velocity correction before first observed excursion or stop, no failure of any of the 190 native rows, no intervention on qualifying B1 quick reference. A candidate window is not a recovered mission.',
        transfer_s=TRANSFER_S,actuator_damping_Nms_per_rad=5.,arms={},settings_sweep=0,failed_matrix_resolves=0,additional_LP=0,additional_QP=0,
        cache='One archive treatment per SHA256 of A, low, high, primary solution, q, v, and original solver status. Exact duplicates share it.')
    for p in inputs():
        res=read(p/'result.json')
        plan['arms'][str(p.relative_to(p.parent.parent))]=dict(source=res['code'],start_s=res['query_start_s'],end_s=res['query_end_s'],
           result_sha256=sha(p/'result.json'),receipt_sha256=sha(p.parent/'receipt.json'))
    assert len(plan['arms'])==16
    if not REG.exists():save(REG,plan)
    prev=read(REG);assert prev['arms']==plan['arms'] and prev['candidate_sha256']==plan['candidate_sha256']
    return prev

def matrices(m,d,qpos,b,i,cfg):
    # q_joint is the original float64 buffer. Recover only free-base orientation
    # from the recorded float32 trace. No integration or trajectory rollout.
    d.qpos[:]=qpos;d.qpos[7:]=b['q_joint'][i]
    d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d);mujoco.mj_crb(m,d)
    M=np.empty((18,18));mujoco.mj_fullM(m,M,d.qM)
    D=np.column_stack((M,-b['J_contact_force'][i].reshape(12,18).T))
    h=b['inverse_dynamics_h'][i];q=b['q_joint'][i];v=b['v_joint'][i]
    A=np.zeros((190,30));lo=np.full(190,-np.inf);hi=np.full(190,np.inf)
    A[:18]=D;lo[:6]=hi[:6]=-h[:6]
    torque=m.actuator_forcerange
    lo[6:18]=torque[:,0]-h[6:];hi[6:18]=torque[:,1]-h[6:]
    ident=np.eye(30)[6:18];jt=m.jnt_range[m.actuator_trnid[:,0]]
    for k,offset in enumerate(HOLD_TIMES):
        s=slice(18+k*12,30+k*12);A[s]=D[6:]+(MEAN_ACC-ACC[k])*ident
        hk=h[6:]+60*(.0009-offset)*v
        lo[s]=(torque[:,0] if k else b['torque_lower'][i])-hk
        hi[s]=(torque[:,1] if k else b['torque_upper'][i])-hk
    mu=cfg['force_pyramid_slope']
    for j in range(4):
        a=138+4*j;col=18+3*j;ii=154+3*j
        A[a:a+4,col:col+3]=[[1,0,-mu],[-1,0,-mu],[0,1,-mu],[0,-1,-mu]];hi[a:a+4]=0.
        if b['active_wbc_contact'][i,j]:
            lo[ii+2]=b['preload_normal_lower'][i,j];hi[ii+2]=b['w62_caps_N'][i,j]
        else:lo[ii:ii+3]=hi[ii:ii+3]=0.
    A[154:166,18:]=np.eye(12)
    for n,a in [(166,2.e-6),(178,2.2e-6)]:
        A[n:n+12]=ident
        lo[n:n+12]=(jt[:,0]-(q+.002*v))/a;hi[n:n+12]=(jt[:,1]-(q+.002*v))/a
    x=np.r_[b['qacc'][i],b['force'][i].ravel()]
    return M,A,lo,hi,x,q,v,h

def evaluate(m,d,pose,b,i,cfg,excess):
    M,A,lo,hi,x,q,v,h=matrices(m,d,pose,b,i,cfg)
    status=int(b['solver_status'][i])
    key=dig(A,lo,hi,x,q,v,[status]);cache=DIR/(key+'.json')
    if not cache.exists():
        a=A@x
        oldratio,_=row_check(a,lo,hi,cfg['qp'],status)
        # The available native recorded A*x components are more accurate than a
        # recomputation from a float32 base quaternion. Compare both explicitly.
        primary_tau=a[18:30]+h[6:]+.054*v
        tau_error=float(max(abs(primary_tau-b['tau_start'][i])))
        mismatch=float(max(abs(a[:6]+h[:6]-b['dynamics_residual'][i])))
        da,dtau=task_direction(M,excess)
        dx=np.r_[da,np.zeros(12)]
        dy=A@dx;fb=float(max(abs(dy[:6])));dy[:6]=0.;dy[138:166]=0.;dy[18:30]=dtau
        frac=step_fraction(a,dy,lo,hi)
        xp=x+frac*dx; y=A@xp
        ratio,idx=row_check(y,lo,hi,cfg['qp'],status)
        joint=np.flatnonzero(excess)
        vstep=v+.002*x[6:18];vnew=v+.002*xp[6:18]
        # Signed projection along the measured excessive closing rates, not a
        # magnitude-only score which could count an acceleration towards a stop.
        inward=float(-np.dot(excess,vnew-vstep)/np.linalg.norm(excess))
        full_change=frac*dtau
        u=b['mapped_u'][i]+full_change/60.
        saved=dict(key=key,rows=190,alpha=frac,overspeed_indices=joint.tolist(),
            closing_excess_rad_s=excess[joint].tolist(),delta_tau_Nm=full_change[joint].tolist(),
            inward_2ms_velocity_change_rad_s=inward,zero_force_edit=bool(np.array_equal(xp[18:],x[18:])),
            base_direction_inf=fb,baseline_ratio=oldratio,candidate_ratio=ratio,worst_row=idx,
            full_input_box_excess_rad=float(np.maximum(m.actuator_ctrlrange[:,0]-u,u-m.actuator_ctrlrange[:,1]).max()),
            reconstruction_tau_inf_Nm=tau_error,reconstruction_base_inf=mismatch,
            changed=bool(np.max(abs(full_change))>1.e-8),inward_command=bool(np.dot(excess,full_change)<0.))
        save(cache,saved)
    return read(cache)

def replay(m,d,p,plan):
    name=p.relative_to(p.parent.parent).as_posix();rec=p/'w55-f'
    b=chunks(rec,'control-*.npz',FILES);cfg=read(rec/'manifest.json')['config']
    q=b['q_joint'];v=b['v_joint'];t=b['time'];jt=m.jnt_range[m.actuator_trnid[:,0]]
    room=np.minimum(q-jt[:,0],jt[:,1]-q)
    diff=closing_speed(q,v,jt);hit=np.flatnonzero(np.any(diff!=0.,axis=1))
    tr=np.load(p/'trajectory.npz')['control']
    assert len(tr)==len(t) and np.max(abs(t-tr[:,0]))<2.e-6 and np.max(abs(q-tr[:,8:20]))<2.e-7
    obj=read(p/'result.json');end=obj['query_end_s']
    inside=t[(room<0).any(1)];first_cross=float(inside[0]) if len(inside) else float(end)
    rows=[dict(time_s=float(t[i]),**evaluate(m,d,tr[i,1:20],b,i,cfg,diff[i])) for i in hit]
    positive=[r for r in rows if r['changed'] and r['inward_command'] and r['inward_2ms_velocity_change_rad_s']>0 and r['time_s']<first_cross]
    maxk=lambda k:max([r[k] for r in rows],default=None)
    original=all(r['baseline_ratio']<=1. for r in rows)
    qualified=original and all(r['candidate_ratio']<=1. and r['zero_force_edit'] for r in rows)
    by_time=[r['time_s'] for r in positive]
    metrics=dict(arm=name,old_result=obj['reason'],old_success=obj['success'],recorded_ticks=len(t),exposed_ticks=len(rows),
        minimum_joint_room_rad=float(room.min()),min_50ms_directional_room_rad=float(np.min(np.where(v>0,jt[:,1]-q,q-jt[:,0])-.05*abs(v))),
        first_exposed_s=rows[0]['time_s'] if rows else None,changed_ticks=sum(r['changed'] for r in rows),
        pre_excursion_inward_ticks=len(positive),first_inward_s=by_time[0] if positive else None,
        first_actual_excursion_s=first_cross if len(inside) else None,old_stop_s=end,
        before_stop_ms=1000*(end-by_time[0]) if positive else None,
        first_inward_example=positive[0] if positive else None,
        strongest_inward_example=max(positive,key=lambda r:r['inward_2ms_velocity_change_rad_s']) if positive else None,
        worst_native_fraction=maxk('candidate_ratio'),worst_baseline_fraction=maxk('baseline_ratio'),
        max_float32_base_error=maxk('reconstruction_base_inf'),max_torque_error_Nm=maxk('reconstruction_tau_inf_Nm'),
        all_reconstructed_rows_pass=qualified,trigger_free=len(rows)==0,
        eligible_inward_intervention=bool(positive and qualified),solver_status_range=np.unique(b['solver_status']).tolist(),
        preexisting_sha256=plan['arms'][name]['result_sha256'],unique_replay_ids_sha256=hashlib.sha256(''.join(z['key'] for z in rows).encode()).hexdigest())
    print(name,'n',len(t),'exposure',len(rows),'before',len(positive),'original',maxk('baseline_ratio'),'candidate',maxk('candidate_ratio'),'gate',metrics['eligible_inward_intervention'],flush=True)
    return metrics,rows

def main():
    DIR.mkdir(exist_ok=True,parents=True);reg=preflight()
    m=mujoco.MjModel.from_xml_path(str(XML));d=mujoco.MjData(m)
    table={};identities=set()
    for p in inputs():
        r,rows=replay(m,d,p,reg);table[r['arm']]=r
        identities.update(z['key'] for z in rows)
    latest=[s for k,s in table.items() if k.startswith('next-b1-')]
    parents={}
    for spec,mode in PARENTS.items():
        key='rv3-value-m'+spec+'-A';pair=[table[f'{key}/{h}-{mode}'] for h in ('loaded','fresh')]
        old_errors=[o for o in pair if not o['old_success']]
        controls=[o for o in latest if spec in o['arm']]
        ok=all(o['eligible_inward_intervention'] for o in old_errors)
        retained=all(o['trigger_free'] for o in controls)
        parents[key]=dict(original_failed=len(old_errors),unchanged_timed_references=len(controls) if retained else 0,
            admissible_R2=bool(old_errors and ok and retained),
            reason='earlier feasible inward command with all original rows preserved' if ok and retained else
                    'no matching WBC demand for the unsaved failed allocation' if spec.endswith('804-s63092') else 'failed window or comparison changed',
            conditional='R1 contact eligibility, signed paired admission and actual mission remain independent')
    result=dict(registered_sha256=sha(REG),candidate_sha256=reg['candidate_sha256'],gate=parents,arms=table,
        records=sum(r['recorded_ticks'] for r in table.values()),fixed_input_exposures=sum(r['exposed_ticks'] for r in table.values()),
        unique_secondary_directions=len(identities),unique_primary_QP=0,additional_LP=0,physics_steps=0,
        timed_quick_trigger_free=sum(r['trigger_free'] for r in latest),timed_quick_total=len(latest),
        arithmetic='M from original MuJoCo CRB, float64 q_joint and normalized archived float32 base attitude. Original h and Jforce. One 18x18 solve maps actuator damping into acceleration and preserves the full floating equation. A bounded scalar direction changes no force or mask. No future observation is used by the controller. Each archive tick is independent, no inferred long-horizon recovery.',
        missing='21.242 s failed allocator inputs not recorded; last successful WBC is not its substitute.')
    save(OUT/'repair-wbc-admission.json',result)
    print(json.dumps(parents),flush=True)
if __name__=='__main__':main()
