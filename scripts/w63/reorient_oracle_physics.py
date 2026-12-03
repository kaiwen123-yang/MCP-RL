"""Paired natural-vs-virgin source patches, live COW state, same fixed first options."""
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from w62.motion.world import DT, save
from w63.ab_material import CausalMaterialBelief
from w63.ab_physics import Options, acquire, fork_query, measured, stop_reason
from w63.ab_target import SOURCE
from w63.cd_projection import CurrentChartProjection
from w63.fr_causal_epoch import FlightFootprint, VERSION
from w63.reorient_oracle import AUTHORITY, CONFIG, NAMES, STORE, read
from w63.reorient_task import DirectedRoute, fixed_option, material_options


def digest_array(*values):
    h=hashlib.sha256()
    for a in values:
        data=np.ascontiguousarray(a)
        h.update(str((data.shape,data.dtype.str)).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def integration(w):
    kind=mujoco.mjtState.mjSTATE_INTEGRATION
    values=np.empty(mujoco.mj_stateSize(w.model,kind))
    mujoco.mj_getState(w.model,w.data,values,kind)
    return values


def selected_cells(w):
    g=w.joint.ground
    rects=w.registry.geometry
    ix=[];area=[]
    for key,i in g.ids.items():
        lo=np.asarray(key)*g.cell
        width=np.maximum(0.,np.minimum(rects[:,2:],lo+g.cell)-np.maximum(rects[:,:2],lo))
        a=float(np.sum(width[:,0]*width[:,1]))
        if a>0 and g.ever_loaded[i] and g.last_owner[i]==SOURCE:
            ix.append(i);area.append(a)
    return np.asarray(ix,int),np.asarray(area,float)


def compatibility(w,idx):
    g=w.joint.ground
    if not len(idx):return False,dict(reason='no_FR_loaded_cells')
    cellset=set(idx.tolist())
    # Check the final MuJoCo configuration, not the beginning of the previous integration substep.
    d=mujoco.MjData(w.model);d.qpos[:]=w.data.qpos
    d.mocap_pos[:]=w.data.mocap_pos;d.mocap_quat[:]=w.data.mocap_quat
    mujoco.mj_kinematics(w.model,d)
    feet=d.geom_xpos[w.feet].copy();feet[:,2]-=w.joint.radii+w.joint.floor_z
    margins=[]
    for xyz in feet:
        touched=cellset.intersection(g.footprint(xyz[:2],create=False)[0])
        if touched:
            height=max(0.,float(np.max(g.e[list(touched),0])*g.h))
            margins.append(float(xyz[2]-height))
    maxstress=float(np.max(np.abs(g.stress[idx])))
    closed_force=float(np.max(abs(g.last_normal[idx])))
    native_consistency=float(np.max(abs(
        g.e[idx]@g.law.ce.T+(g.e[idx]-g.q[idx])@g.law.co.T-g.stress[idx])))
    ok=bool(not np.any(g.loaded[idx]) and closed_force<=1.e-9 and maxstress<=1.e-8 and
            native_consistency<=1.e-8 and (not margins or min(margins)>0.) and g.domain_exit is None)
    return ok,dict(max_abs_zero_traction_MPa=maxstress,max_cell_normal_N=closed_force,
        reconstructed_stress_error_MPa=native_consistency,loaded_cells=int(g.loaded[idx].sum()),
        minimum_sole_minus_both_surfaces_m=min(margins) if margins else None,
        any_sole_over_cell=bool(margins),hard_domain_exit=g.domain_exit)


def plant_state(w,idx,area):
    g=w.joint.ground
    z=g.e[idx,0]*g.h
    ee,qq,ss,res=g.law.step(g.e[idx].copy(),g.q[idx].copy(),np.full(len(idx),-.0002/g.h),DT,np.ones(len(idx),bool))
    weights=area/area.sum()
    return dict(time_s=float(w.data.time),residual_m=float(weights@(-z)),surface_range_m=[float(z.min()),float(z.max())],
                q_l2_mean=float(weights@np.linalg.norm(g.q[idx],axis=1)),
                normal_probe_0p2mm_N=float(np.dot(weights,np.maximum(-ss[:,0],0.))*g.area*1e6*g.gamma),
                probe_principal_strain_max=float(np.abs(ee).max()),probe_constitutive_max_residual=float(np.abs(res).max()),
                e_q_stress_sha256=digest_array(g.e[idx],g.q[idx],g.stress[idx]),
                current_internal_rows=dict(e=g.e[idx],q=g.q[idx],stress_MPa=g.stress[idx]),
                probe_semantics='offline original 2ms displacement-controlled probe, weights normalized to one full sole')


def public_state(w):
    c=Options(w,None,False).context(float(w.data.time))
    return {k:c[k] for k in ('t','target','feet','fz','contact','velocity','body_xy','v_ref','pending_pair','mask','phase','progress_m')}


def estimates(w):
    c=Options(w,None,False).context(float(w.data.time));out={}
    for vis in ('reset','age_only','private_per_foot','shared'):
        bank=CausalMaterialBelief.from_support(w.support,visibility=vis,target=c['target'])
        out[vis]=dict(at=c['t'],last_observed_s=bank.time,version=bank.version,candidate_probes=material_options(bank,c))
    return out


class Treatment:
    def __init__(self,mode,history,idx,area):
        self.option=fixed_option(mode)
        self.idx,self.area=idx,area
        self.history=history
    def bind(self,w):
        g=w.joint.ground;ix=self.idx
        pre=plant_state(w,ix,self.area)
        contact_ok,certificate=compatibility(w,ix)
        if not contact_ok:raise ValueError('Incompatible local boundary at the intervention')
        p=public_state(w)
        identity=digest_array(integration(w),w.data.ctrl,p['feet'],p['fz'],p['mask'])
        if self.history=='fresh':
            # Same material law and complete cells, substituted only while unloaded and geometrically clear.
            g.e[ix]=0.;g.q[ix]=0.;g.stress[ix]=0.
            g.loaded[ix]=False;g.ever_loaded[ix]=False;g.last_owner[ix]=-1;g.last_load_event_id[ix]=-1
            g.last_release[ix]=np.nan;g.last_area[ix]=0.;g.last_normal[ix]=0.
            # Source registration/public event ledger, true past logs and the measurement-only
            # observer, action queue, RNG and already committed swing stay with the living parent.
        q=public_state(w)
        after=digest_array(integration(w),w.data.ctrl,q['feet'],q['fz'],q['mask'])
        if identity!=after or p['target']!=q['target']:raise ValueError('Replacement changed public state')
        self.boundary=dict(history=self.history,compatibility=certificate,pre=pre,post=plant_state(w,ix,self.area),
                           robot_control_observation_digest=identity,public_target_unchanged=True)
        save(w.out/'intervention.json',self.boundary)
        self.option.bind(w)
    def __call__(self,c):
        return self.option(c)
    def finish(self,r):
        commits=[e for e in r.get('events',[]) if e['event']=='support_commit']
        r['first_commit']=commits[0] if commits else None
        r['actual_issue_count']=sum(e['event']=='option_issued' for e in r.get('events',[]))
        r['intervention_history']=self.history


def ledger(r,mode,history):
    root=dict(history=history,mode=mode,option=NAMES[mode],started=False,query_steps=0,
              task_complete=False,success=False,work_J=None,reason='unrun')
    root.update(r)
    return root


def common_prefix(w,dest,at):
    w.branch_outputs(dest)
    runner=Options(w,fixed_option(0),False)
    w.ctl.w63_runner=runner
    runner.policy.bind(w);runner.select(float(w.data.time))
    why='no_compatible_four_way_split_in_2s'
    while w.data.time<at+2.-DT/2 and not w.stop:
        try:w.step(True)
        except Exception as exc:stop_reason(w,exc)
        if w.stop:why=w.stop;break
        if w.registry.interference is not None:why='competing_load_before_common_split';break
        if w.registry.release is None:continue
        c=runner.context(float(w.data.time))
        if not np.all(c['mask']):continue
        ix,area=selected_cells(w);ok,detail=compatibility(w,ix)
        if ok:
            w.flush();w.save_trajectory();return (ix,area,detail),None
    w.flush();w.save_trajectory()
    return None,why


def execute(name):
    spec=read(CONFIG);parent=next(v for v in spec['parents'] if v['job']==name)
    root=STORE/name;root.mkdir(exist_ok=True,parents=True)
    rows=[]
    rec=dict(id=name,parent=parent,case='A',assignment_count=8,assigned_histories=['loaded','fresh'],
             assigned_options=NAMES,formal_used=0,policy_updates=0,deadline=None,wall_deadline_enabled=False,
             kill_on_conversation_end=False,acquisition_steps=0,common_continuation_steps=0)
    def finish(reason):
        present={(r['history'],r['mode']) for r in rows}
        for m in range(4):
            for h in ('loaded','fresh'):
                if (h,m) not in present:rows.append(ledger(dict(reason=reason),m,h))
        rec.update(branches=rows,status=reason,real_queries=sum(x['query_steps']>0 for x in rows),
                   physics_steps=rec['acquisition_steps']+rec['common_continuation_steps']+sum(x['query_steps'] for x in rows))
        save(root/'receipt.json',rec)
    if not read(STORE/AUTHORITY/'receipt.json')['released']:
        finish('unrun_unverified_option_authority');return
    recorded=STORE/parent['registered_job']/'support/registration.json'
    if hashlib.sha256(recorded.read_bytes()).hexdigest()!=parent['original_registration_sha256']:
        finish('unrun_original_registration_changed');return
    w=acquire(root/'support','A',parent['material'],parent['seed'],mixins=(CurrentChartProjection,),
              registry_factory=FlightFootprint,source_epoch_version=VERSION)
    rec.update(acquisition_steps=w.joint.physics_steps,rebuilt_sha256=w.prefix_sha)
    if w.prefix_sha!=parent['native_prefix_sha256']:
        finish('original_physical_parent_not_reproduced');return
    if w.stop or w.registry.geometry is None:
        finish(w.stop or 'source_missing');return
    t_reg_fork=float(w.data.time);initial_steps=w.joint.physics_steps
    valid,reason=common_prefix(w,root/'common',t_reg_fork)
    rec['common_continuation_steps']=w.joint.physics_steps-initial_steps
    if valid is None:
        finish(reason);return
    ix,area,certificate=valid
    t=float(w.data.time);horizon=t_reg_fork+24.-t;lead_work=w.work_j
    ctx=public_state(w);g=w.joint.ground
    index_to_key={i:list(k) for k,i in g.ids.items()}
    split=dict(id=name,case='A',material=parent['material'],seed=parent['seed'],registered_fork_s=t_reg_fork,
             parent_support_sha256=w.prefix_sha,fork_s=t,absolute_end_s=t_reg_fork+24.,query_remaining_s=horizon,
             robot_integration_state_sha256=digest_array(integration(w)),home_xy=w.mission.home,
             pre_action_public=ctx,goal_gap_age_s=t-w.registry.release,
             confirmed_release_s=w.registry.release,pre_action_causal_estimates=estimates(w),
             current_material_truth=plant_state(w,ix,area),treated_cell_keys=[index_to_key[i] for i in ix],
             target_intersection_areas_m2=area,whole_treated_cells_m2=float(len(ix)*g.cell**2),compatibility=certificate,
             common_work_J=lead_work,common_slip_m=w.slip_m,common_events=w.registry.score()['events'])
    save(root/'split.json',split);rec.update(split_file=str(root/'split.json'),fork_s=t,
        split_sha256=hashlib.sha256((root/'split.json').read_bytes()).hexdigest())
    for mode in range(4):
        for history in ('loaded','fresh'):
            path=root/f'{history}-{mode}'
            r=fork_query(w,path,Treatment(mode,history,ix,area),task='choice',target='dynamic',horizon=horizon)
            commit=r.get('first_commit')
            row=ledger(dict(started=bool(r['query_steps']),query_steps=r['query_steps'],source_missing=r['source_missing'],
                task_complete=r.get('completed_query_window',False),success=r['success'],reason=r['reason'],
                work_J=lead_work+r['absolute_work_J'],query_interval_s=[r['query_start_s'],r['query_end_s']],
                peak_force_N=r['max_vertical_force_N'],progress_m=r['progress_m'],home_error_m=r['home_error_m'],
                stable_terminal=r.get('terminal_stability_100ms'),route_returned=r.get('route_returned'),
                physical_termination=r.get('physical_termination'),slip_m=split['common_slip_m']+r['slip_m'],
                first_commit=commit,first_committed_requested_mode=bool(commit and commit['option']==mode),
                issued_count=r.get('actual_issue_count',0),result_file=str(path/'result.json')),mode,history)
            rows.append(row);save(root/'running.json',dict(**rec,branches=rows))
        if mode==0 and not all(q['success'] and q['first_committed_requested_mode'] for q in rows):
            finish('task_repair_before_oracle_matrix');return
    finish('restricted_candidates_closed')


if __name__=='__main__':execute(sys.argv[1])
