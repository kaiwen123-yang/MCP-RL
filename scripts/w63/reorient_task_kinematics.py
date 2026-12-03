"""Post-hoc RR model-joint-range and landing witnesses at recorded body poses, without integrating the plant."""
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from w62.motion.world import read,save,BASE,RESULTS,RAW
from w63.ab_native import overlap
from w63.ab_target import SOLE
from w63.reorient_task_geometry import STORE,axes,bounded_patch

ID='reorient-B-rr-native-kinematics-v1'

def endpoint_solver(model,geom,joints):
    data=mujoco.MjData(model)
    qi=model.jnt_qposadr[joints];di=model.jnt_dofadr[joints]
    bounds=model.jnt_range[joints].T
    def solve(qpos,goal):
        data.qpos[:]=qpos
        def position(j):
            data.qpos[qi]=j;mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
            return data.geom_xpos[geom].copy()-goal
        def derivative(j):
            position(j)
            jp=np.zeros((3,model.nv))
            mujoco.mj_jacGeom(model,data,jp,None,geom)
            return jp[:,di]
        result=least_squares(position,np.clip(qpos[qi],bounds[0],bounds[1]),jac=derivative,bounds=bounds,
                             xtol=1e-10,gtol=1e-10,ftol=1e-10,max_nfev=35)
        err=float(np.linalg.norm(position(result.x)))
        return dict(goal_xyz_m=goal,RR_q_rad=result.x,error_m=err,within_0p1mm=err<=1.e-4,
                    min_model_joint_limit_margin_rad=np.minimum(result.x-bounds[0],bounds[1]-result.x).min())
    return solve

def main():
    out=STORE/ID;out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for case in 'AB':
        ref=f'w59-b3-{case.lower()}-original-e30-a01'
        xml=RAW/ref/'model/G1-project-go2.xml'
        original=read(RESULTS/'w59/episodes'/(ref+'-resolved.json'))
        model=mujoco.MjModel.from_xml_path(str(xml));tip=model.geom(original['model']['foot_geom_names'][3]).id
        solver=endpoint_solver(model,tip,np.array([model.joint('RR_'+n+'_joint').id for n in ('hip','thigh','calf')]))
        for m in range(630801,630805):
            for seed in (63091,63092):
                name=f'p2-ac-m{m}-s{seed}-{case}';d=STORE/name;p=d/'A0C0';r=p/'result.json'
                row=dict(job=name,case=case,material=m,seed=seed);rows.append(row)
                if not r.exists():row['reason']='unsealed';continue
                reg=read(d/'support/registration.json');target=reg['observed_footprint']
                if target is None:row['reason']='source_missing';continue
                with np.load(p/'trajectory.npz') as z:x=z['control'].astype(float)
                t=x[:,0];fork=reg['native_fork_point_s']
                candidates=[]
                for sw in read(p/'b0-swings.json'):
                    if sw['leg']!=3 or not fork-1e-7<=sw['time_s']<fork+11.:continue
                    ix=int(np.argmin(abs(t-sw['time_s'])));it=int(np.argmin(abs(t-sw['planned_touchdown_s'])))
                    if abs(t[ix]-sw['time_s'])>.002 or abs(t[it]-sw['planned_touchdown_s'])>.002:continue
                    a=axes(x[ix,4:8]);nom=np.array(sw['nominal']);tgt=np.array(target['xy'])
                    delta=(tgt-nom[:2])@a;rr=np.asarray(target['rectangles'])
                    any_pos,lower,upper,xy=bounded_patch(nom[:2],a,rr,tgt)
                    candidates.append((lower,-np.linalg.norm(delta),sw['time_s'],xy,ix,it,nom,a,delta,any_pos,upper,sw))
                if not candidates:row['reason']='no_committed_outbound_RR_swing';continue
                lower,_,_,xy,ix,it,nom,a,delta,any_pos,upper,sw=max(candidates,key=lambda z:(z[0],z[1],-z[2]))
                clipped=np.clip(delta,[-.022,-.015],[.022,.015]) if xy is None else xy
                point=nom.copy();point[:2]+=a@clipped
                whole=np.r_[target['xy'],nom[2]]
                end=x[it,1:20];lift=x[ix,1:20]
                ztoe=x[:,73]-float(model.geom_size[tip,0])
                qmask=(t>=sw['time_s'])&(t<sw['planned_touchdown_s']+.25)
                elevated=qmask&(ztoe>=.001)&(x[:,85]<1.)
                clear_start=None;clear=None;touch=None
                for k in np.flatnonzero(qmask):
                    if clear is None:
                        if not elevated[k]:clear_start=None;continue
                        if clear_start is None:clear_start=t[k]
                        elif t[k]-clear_start>=.040-2e-6:clear=t[k]
                    elif x[k,85]>=1.:
                        touch=dict(t=t[k],RR_geom_xyz_m=x[k,71:74],Fz_N=x[k,85],overlap_fraction=overlap(x[k:k+1,71:73],rr)[0]/SOLE)
                        break
                row.update(reason='measured',source_prefix=reg['parent_support_sha256'],source_xy=tgt,
                       outbound_swings=len(candidates),positive_chart_swings=sum(z[9] for z in candidates),
                       at_s=sw['time_s'],planned_td_s=sw['planned_touchdown_s'],nominal_xyz=nom,
                       target_minus_nominal_body_m=delta,best_chart_offset_m=clipped,chart_fraction_lower=lower,chart_fraction_upper=upper,
                       commanded_xyz=sw['landing'],actual_at_planned_td_xyz=x[it,71:74],actual_at_planned_td_Fz_N=x[it,85],
                       measured_post_clearance_RR_load_500Hz=touch,chart_witness_IK_on_liftoff_base=solver(lift,point),
                       chart_witness_IK_on_observed_td_base=solver(end,point),source_centroid_IK_on_observed_td_base=solver(end,whole))
    summary={}
    for case in 'AB':
        used=[r for r in rows if r['case']==case and r['reason']=='measured']
        summary[case]=dict(assigned=8,analyzed=len(used),any_outbound_chart_overlap=sum(r['positive_chart_swings']>0 for r in used),
          sampled_20pct=sum(r['chart_fraction_lower']>=.2 for r in used),
          sampled_20pct_and_IK_at_observed_td=sum(r['chart_fraction_lower']>=.2 and r['chart_witness_IK_on_observed_td_base']['within_0p1mm'] for r in used),
          source_centroid_IK_model_domain=sum(r['source_centroid_IK_on_observed_td_base']['within_0p1mm'] for r in used))
    save(out/'receipt.json',dict(id=ID,assigned=16,rows=rows,summary=summary,physics_steps=0,optimizer_training_steps=0,
        evidence='Each sealed A0C0 first outbound pass. Choose swing with greatest witnessed target overlap, then nearest nominal and earliest event. Model FK/IK evaluated on both actual liftoff and subsequent touchdown-time base pose, the latter only in offline diagnosis. Model-joint feasibility alone does not prove dynamic tracking; compare commanded versus actual geometry and recorded 500Hz touchdown independently.'))
def observed_touchdown():
    # Keep the previously recorded scheduled-touchdown kinematic witness. This
    # second measurement uses the first loaded 500 Hz frame after confirmed RR flight.
    original=read(STORE/ID/'receipt.json')
    rows=[]
    for case in 'AB':
        ref=f'w59-b3-{case.lower()}-original-e30-a01'
        xml=RAW/ref/'model/G1-project-go2.xml'
        meta=read(RESULTS/'w59/episodes'/(ref+'-resolved.json'))
        m=mujoco.MjModel.from_xml_path(str(xml))
        fk=endpoint_solver(m,m.geom(meta['model']['foot_geom_names'][3]).id,
                           np.array([m.joint('RR_'+n+'_joint').id for n in ('hip','thigh','calf')]))
        for r in original['rows']:
            if r['case']!=case:continue
            row=dict(case=case,job=r['job'],reason=r['reason']);rows.append(row)
            touch=r.get('measured_post_clearance_RR_load_500Hz')
            if not touch:row['actual_touch_available']=False;continue
            with np.load(STORE/r['job']/'A0C0/trajectory.npz') as z:track=z['control']
            idx=int(np.argmin(abs(track[:,0].astype(float)-touch['t'])))
            realq=track[idx,1:20].astype(float)
            result=fk(realq,r['chart_witness_IK_on_observed_td_base']['goal_xyz_m'])
            centr=fk(realq,r['source_centroid_IK_on_observed_td_base']['goal_xyz_m'])
            row.update(actual_touch_available=True,actual_touch_s=touch['t'],scheduled_touch_s=r['planned_td_s'],
                       chart_fraction_lower=r['chart_fraction_lower'],chart_fit=result,centroid_fit=centr)
    summary={c:dict(assigned=8,actual_td_frames=sum(r.get('actual_touch_available',False) and r['case']==c for r in rows),
              chart_ge20pct_and_joint_range_witness=sum(r.get('actual_touch_available',False) and r['case']==c
                    and r['chart_fraction_lower']>=.2 and r['chart_fit']['within_0p1mm'] for r in rows),
              centroid_joint_range_witness=sum(r.get('actual_touch_available',False) and r['case']==c
                    and r['centroid_fit']['within_0p1mm'] for r in rows)) for c in 'AB'}
    save(STORE/ID/'observed-touchdown.json',dict(summary=summary,rows=rows,physics_steps=0,
        original_fields='on_observed_td_base in receipt.json is the observed robot pose at scheduled touchdown, not the first measured later >=1 N contact. This file uses the post-flight measured touchdown frame.'))

if __name__=='__main__':
    import sys
    observed_touchdown() if sys.argv[1:]==['--observed-touchdown'] else main()
