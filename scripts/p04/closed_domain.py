"""Paired development stress test on a real native P04 simulation.
One W61 CPU lease per physical parent. No training or hardware.
"""
import sys,os,traceback,hashlib,json
from pathlib import Path
import numpy as np
import torch
import mujoco
from p04 import native_p1 as p,closed_native as cl,closed_joint as joint,closed_permission as permit
from p04.closed_domain_plan import TABLE,SEED,generate
from p03.f_clock import require,sha
from w62.motion.world import MotionWorld,read,save,run_support,PROTOCOL
from w63.ab_physics import OptionRoute,OptionControl,Footprint,support_hash
from w61.material.coupons import conditions
from tm02.s1_material import ReferenceColumns

ARMS=("ppo_pd9_prep","ppo_student_prep")
FIELDS=("start_s injected_Fx injected_Fy injected_Fz injected_Mx injected_My injected_Mz "
        "lever_x lever_y lever_z hard_load_contacts max_hard_mu_error soft_loaded "
        "soft_moving max_tangential_error_N max_soft_qfrc_error max_measured_soft_error_N "
        "unmatched_soft_tangent_delta_N")

def design(i):
    panel=read(TABLE)
    require(hashlib.sha256(TABLE.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==
            "0b9942395c1108179574ecc7d6a1adb7e2dff892486b85545d80b64186ce9ae4"
            and panel["seed"]==SEED and 0<=i<12,"domain panel identity")
    d=panel["parents"][i]
    require(d["parent"]==i and d["id"]==f"P04-dev-DR-{i:02d}","domain index")
    spec=p.design(i%8)
    spec.update(parent=i,group="DR",protocol="P04-dev-DR",route=d["route"],case=d["case"],
        entry=d["entry"],medium=d["medium"],specimen=d["specimen"],seed=SEED,
        load_kg=d["load_kg"],load_offset_body_m=d["load_offset_body_m"],
        domain=d,panel_sha256=sha(TABLE),generator_sha256=sha(TABLE.with_name("closed_domain_plan.py")),
        method="student",model_seed=7651,policy_seed=6201,cards={cl.CARD:250},
        arms=ARMS,require_moving_prior=True,reference=None,
        action="Frozen PPO vertical-force input and differential preparation; original B0 and WBC.",
        autonomy="B0 permission required at every swing; original force gate, no extra veto.")
    return spec

def law_snapshot(law):
    return {name:np.asarray(getattr(law,name)).tolist() for name in ("ce","co","v","a","o")}

class Domain:
    """Perturb the physical world only. The estimator, MPC and WBC are unchanged."""
    def __init__(self,w,spec):
        self.w=w
        self.d=d=spec["domain"]
        j=w.joint;m=w.model
        self.floor=m.geom("floor").id
        self.base=m.body("trunk").id
        self.hard_ids=np.r_[self.floor,w.feet].astype(int)
        self.foot_index={int(x):k for k,x in enumerate(w.feet)}
        self.mu0=m.geom_friction[self.hard_ids].copy()
        require(np.all(self.mu0[:,0]==.5) and m.npair==0,"unexpected native floor contact")
        require(j.ground.kind=="tm02_anchor","unrecognized physical material")
        self.load=np.array([0.,0.,-9.81*d["load_kg"]])
        self.offset=np.asarray(d["load_offset_body_m"])
        self.armed=False
        self.rows=[]
        self.raw_ground=j.ground.step
        self.raw_before=j.before_physics
        self.raw_after=j.after_physics
        j.ground.step=self.ground
        j.before_physics=self.before
        j.after_physics=self.after

    def ground(self,feet,velocity,dt,t,log=True):
        force,indent,maps=self.raw_ground(feet,velocity,dt,t,log=log)
        # Ground.step uses one tangential velocity for each sole and sums
        # column normals. Keep its normal law, column states and history.
        if self.armed and self.d["soft_mu"]!=.5:force[:,:2]*=self.d["soft_mu"]/.5
        return force,indent,maps

    def before(self,dt,phase):
        w=self.w;m=w.model;data=w.data;j=w.joint
        if phase!="initial_stand" and not self.armed:
            self.armed=True
            m.geom_friction[self.hard_ids,0]=self.d["hard_mu"]
            require(np.array_equal(m.geom_friction[self.hard_ids,1:],self.mu0[:,1:]),"other friction drift")
        if not self.raw_before(dt,phase):return False
        if not self.armed:return True
        lever=data.xmat[self.base].reshape(3,3)@self.offset
        moment=np.cross(lever,self.load)
        prior=data.xfrc_applied[self.base].copy()
        data.xfrc_applied[self.base,:3]+=self.load
        data.xfrc_applied[self.base,3:]+=moment
        self.added=data.xfrc_applied[self.base]-prior
        self.lever=lever
        self.start=float(data.time)
        if np.any(j.soft):
            generalized=np.zeros(m.nv)
            for k in np.flatnonzero(j.soft):
                point=j.force_boundary_bottom[k].copy()
                point[2]+=j.floor_z
                mujoco.mj_applyFT(m,data,j.force[k],np.zeros(3),point,
                    int(m.geom_bodyid[w.feet[k]]),generalized)
            self.qerror=float(abs(generalized-data.qfrc_applied).max())
        else:self.qerror=0.
        return True

    def after(self,dt,actual):
        w=self.w;data=w.data;j=w.joint
        if self.armed:
            count=0;err=0.
            for k in range(data.ncon):
                c=data.contact[k]
                x,y=int(c.geom1),int(c.geom2)
                foot=y if x==self.floor else x if y==self.floor else -1
                idx=self.foot_index.get(foot)
                if idx is None or j.soft[idx] or actual[idx,2]<=1.:continue
                count+=1
                err=max(err,float(abs(c.friction[0]-self.d["hard_mu"])),float(abs(c.friction[1]-self.d["hard_mu"])))
            loaded=int(np.sum(j.soft&(actual[:,2]>1.)))
            moving=0;law_err=meas_err=contrast=0.
            if loaded:
                select=j.soft&(actual[:,2]>1.)
                v=j.velocity[select,:2]
                speed2=np.sum(v*v,axis=1)
                unit=-actual[select,2,None]*v/np.sqrt(speed2[:,None]+.01**2)
                moving=int(np.sum(speed2>1.e-10))
                law_err=float(abs(actual[select,:2]-self.d["soft_mu"]*unit).max())
                meas_err=float(abs(actual[select]-j.force[select]).max())
                contrast=float(abs(actual[select,:2]-.5*unit).max())
            self.rows.append([self.start,*self.added,*self.lever,count,err,loaded,moving,law_err,
                              self.qerror,meas_err,contrast])
        return self.raw_after(dt,actual)

    def flush(self,folder):
        log=np.asarray(self.rows,float).reshape(-1,len(FIELDS.split()))
        self.rows=[]
        if not len(log):return dict(samples=0,verified=False)
        prior=self.d
        np.savez_compressed(folder/"domain-physics.npz",samples=log,fields=FIELDS)
        force_err=float(abs(log[:,1:4]-self.load).max())
        moment_err=float(abs(log[:,4:7]-np.cross(log[:,7:10],self.load)).max())
        timeline=bool(np.allclose(np.diff(log[:,0]),.0002,atol=1.e-10,rtol=0))
        hard=int(log[:,10].sum());soft=int(log[:,12].sum());moving=int(log[:,13].sum())
        hard_err,law_err,qerr,meas_err,contrast=[float(log[:,j].max()) for j in (11,14,15,16,17)]
        torque=float(np.linalg.norm(log[:,4:7],axis=1).max())
        load_ok=force_err<1e-10 and moment_err<1e-10 and (not prior["load_kg"] or torque>1.e-6)
        expected=(hard>0 if prior["medium"]=="rigid" else
                  moving>0 and (prior["soft_mu"]==.5 or contrast>1.e-6))
        valid=bool(timeline and load_ok and expected and hard_err<1.e-10 and
                   max(law_err,qerr,meas_err)<1.e-8)
        result=dict(samples=len(log),start_s=log[0,0],end_s=log[-1,0]+.0002,
            first_injected_wrench=log[0,1:7],peak_moment_Nm=torque,force_error_N=force_err,
            moment_error_Nm=moment_err,loaded_hard_contacts=hard,hard_mu_error=hard_err,
            loaded_soft_foot_samples=soft,moving_loaded_soft_samples=moving,
            soft_tangential_error_N=law_err,soft_generalized_error=qerr,soft_force_readback_error_N=meas_err,
            peak_tangent_change_vs_mu_half_N=contrast,assigned_medium_witness=expected,
            load_verified=load_ok,substeps_contiguous=timeline,verified=valid,
            sha256=sha(folder/"domain-physics.npz"))
        save(folder/"domain-physics.json",result)
        return result

def build(path,spec,control):
    cfg=read(PROTOCOL)
    cfg.update(id=spec["protocol"],support_s=2.,query_s=34.,query_turn_s=32.,goal_out_x_m=3.)
    d=spec["domain"]
    entry=cfg["development_cases"][spec["case"]]
    entry.update(vy=d["vy_m_s"],yaw_rad=d["yaw_rad"])
    w=MotionWorld(path/"support",spec["case"],spec["specimen"],cfg,
                  (control,p.f.GateTrace,p.f.CurrentChartProjection,OptionControl))
    w.registry=Footprint();w.registry.closed=True
    w.mission=OptionRoute(w.mission.task,cfg)
    w.mission.lateral=0.;w.mission.route_speed=.215
    w.ctl.w62_target_xy=None
    yaw=d["yaw_rad"]
    q=np.array([np.cos(yaw*.5),0.,0.,np.sin(yaw*.5)])
    require(np.allclose(w.data.qpos[3:7],q,atol=1e-14,rtol=0.) and w.data.qvel[1]==d["vy_m_s"],"initial orientation or speed")
    law=law_snapshot(w.joint.ground.law)
    if spec["specimen"] is not None:
        par,_=conditions(spec["specimen"],read(p.ROOT/"experiments/terrain_memory/w61/material/family-v1.json"))
        require(law_snapshot(ReferenceColumns(par))==law,"specimen did not reach physical columns")
    w.domain=Domain(w,spec)
    start=dict(domain=d,xml_sha256=sha(w.xml),actual_quat=w.data.qpos[3:7].copy(),
        actual_vy=w.data.qvel[1],original_friction=w.domain.mu0,model_mass=w.ctl.mass,physical_law=law,
        unchanged_controller_mu=w.ctl.cfg["force_pyramid_slope"],load_model="external gravity and body-offset moment")
    save(path/"initial.json",start)
    run_support(w)
    w.prefix_sha=support_hash(w.out/"support-end.npz")
    w.initial_seed=spec["seed"]
    with np.load(w.out/"trajectory.npz") as z:tr=z["control"]
    initial_ok=bool(len(tr) and np.array_equal(tr[0,4:8],q.astype("f4")) and tr[0,21]==np.float32(d["vy_m_s"]))
    save(w.out/"registration.json",dict(initial=entry,specimen=spec["specimen"],prefix=w.prefix_sha,
        actual_start_verified=initial_ok,protocol=cfg))
    if w.stop:return w
    require(initial_ok,"initial telemetry")
    w.branch_outputs(path/"approach")
    if spec["route"]=="reverse":w.mission.home=np.array([-.85,0.])
    w.ctl.w63_runner=p.f.Options(w,p.f.Decision(),False)
    w.ctl.w63_runner.select(w.ctl.w63_runner.start)
    w.ctl.w63_projection_method="cpu"
    w.ctl.w63_projection_log=[]
    return w


def select(w,spec):
    history,counts=cl.select(w,spec)
    info=w.domain.flush(w.out)
    counts.update(physical_effect_verified=info["verified"])
    return history,counts

def configure(w,spec,card,arm,tr,a,b):
    require(not w.domain.rows and arm in ARMS,"branch contamination")
    joint.configure(w,spec,card,arm,tr,a,b)
    w.ctl.live_permission=True
    w.ctl.permissions=[]
    return evaluate

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    physical=w.domain.flush(w.out)
    result=permit.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    require(physical["samples"]==doc["steps"],"domain clock")
    result.update(physical=physical,actual_mask_first=soft[0] if len(soft) else None,
        soft_foot_sample_fraction=soft.mean(0) if len(soft) else None,
        terminal_failure=doc.get("stop"))
    return result

def reconcile(path,d):
    spec=d["spec"]
    rows=d["rows"]
    d.update(unissued=2-len(rows),pair_verified=False,physical_effect_verified=False,
        prefix_verified=False,source_group=spec["domain"]["source_group"])
    if (path/"parent.json").exists():
        z=read(path/"parent.json")
        d.update(entrance=dict(mean=z["directed_pre200_mean_m_s"],minimum=z["directed_pre200_min_m_s"],
            entry=z["entry"],mask=z["material_mask"],tick=z["notice_tick"]),
            parent_sha256=sha(path/"parent.json"),robot_sha=z["stamp"]["robot"])
    if len(rows)!=2:return d
    keys=[cl.CARD+"-"+arm for arm in ARMS]
    if not all(k in rows for k in keys):return d
    x,y=[rows[k] for k in keys]
    if any("technical_error" in r or "physical" not in r for r in (x,y)):return d
    a=x["window"][0]
    starts=[q for r in (x,y) for q in [r["transfer"]["first_nonzero"],r["first_policy_tick"]] if q is not None]
    cut=min(starts)-a if starts else min(x["ticks"],y["ticks"])
    require(cut>=0 and x["window"]==y["window"],"same mission")
    old,new=[path/k for k in keys]
    diff=cl.compare(old,new,cut)
    with np.load(old/"domain-physics.npz") as u,np.load(new/"domain-physics.npz") as v:
        equal_forcing=bool(np.array_equal(u["samples"][:10*cut],v["samples"][:10*cut]))
    with np.load(old/"trajectory.npz") as u,np.load(new/"trajectory.npz") as v:
        equal_entry=bool(len(u["control"]) and len(v["control"]) and
                         np.array_equal(u["control"][0,:38],v["control"][0,:38]))
    mask=p.MASKS[spec["medium"]]
    d["prefix_verified"]=bool(diff["passed"] and equal_forcing and equal_entry and
        x["parent_sha256"]==y["parent_sha256"]==d["parent_sha256"] and
        d["entrance"]["minimum"]>=.05 and d["entrance"]["mean"]>=.10 and
        d["entrance"]["entry"]==spec["entry"] and d["entrance"]["mask"]==mask)
    d["physical_effect_verified"]=bool(d["eligible_counts"].get("physical_effect_verified") and
        all(r["physical"]["verified"] for r in (x,y)))
    d["pair_verified"]=bool(d["status"]=="complete" and d["prefix_verified"] and d["physical_effect_verified"] and
        all(r["completed"] and r["hard"] and not r["hard"]["bad_ticks"] and r["input_margin_rad"]>=0. and
            r["hard"]["samples"]==r["ticks"] and r["policy_force_verified"] and
            r["changed_force_inputs"] and r["transfer"]["nonzero_applied"] and
            not r.get("hold_violation") and not r.get("unbound_lift_ticks") for r in (x,y)))
    d["checks"].update(common_prefix=diff,same_physical_prefix=equal_forcing,
        same_initial_state=equal_entry,first_possible_difference=starts and min(starts) or None)
    d["student_minus_pd9"]={k:y[k]-x[k] for k in ("directed_progress_m","end200_mean_v_m_s",
        "work_J","slip_m","peak_force_N") if x.get(k) is not None and y.get(k) is not None}
    return d

def main():
    require(os.getenv("W61_SLOTS") and os.getenv("CODEX_HOOK")=="0","W61 required")
    torch.set_num_threads(1)
    i=int(sys.argv[1])
    spec=design(i)
    path=p.OUT/spec["domain"]["id"]
    path.mkdir(parents=True,exist_ok=False)
    save(path/"allocation.json",spec)
    try:
        d=p.execute(spec,path,control=permit.Permission,setup=build,select=select,configure=configure)
        reconcile(path,d)
    except Exception:
        s=path/"status.json"
        d=read(s) if s.is_file() else dict(id=path.name,spec=spec,planned=2,rows={},branch_steps=0)
        d.update(status="technical_error",error=traceback.format_exc(),unissued=2-len(d["rows"]),
            pair_verified=False,physical_effect_verified=False,prefix_verified=False)
    save(path/"status.json",d);save(path/"result.json",d)
    print(path.name,d["status"],d["pair_verified"],d["physical_effect_verified"],d["prefix_verified"],flush=True)

if __name__=="__main__":main()

