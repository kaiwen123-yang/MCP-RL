"""One native COW release with separately leased shadow and intervening arms.
Only an extra veto at the original legal launch point. No GRF replacement.
"""
import os,sys,time,types,hashlib
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
import torch
from p02x.resident import POOL
from p04 import native_p1 as p
from p04.native_review import packet
from p03.f_clock import require,tick,sha
from w62.motion.world import DT,PHYS,Rotation,mujoco,contact_state,save,read

MODEL_SEED=7651
RISK=.20
CARD="short_brake"
METHOD="reset_transfer_only"
TIMES="tick replan infer_ns sense_total_ns mission_observer_ns controller_ns schedule_ns gate_ns mpc_ns wbc_ns write_ns full_ns"
CANDIDATES="tick support0 support1 original_ready original_due native_allow model_ready predicted20 veto_requested veto_applied committed"
# Instrumented copy of the pinned MotionWorld.step. Only observe/record,
# preserving the exact native control and ten original integration steps.
def timed_step(self, support):
    d, model, joint, ctl, mission = self.data,self.model,self.joint,self.ctl,self.mission
    t = float(d.time)
    mujoco.mj_forward(model,d)
    begin_ns=clock()
    ctl.begin_tick(self)
    ori = Rotation.from_quat(d.qpos[[4,5,6,3]]).as_euler('xyz')
    contact,grf,_ = joint.contacts(contact_state(model,d,self.feet,self.allowed,True))
    sensed_ns=clock()
    goal,heading = mission.update(t,DT,d.qpos[:3],d.qvel[:3].copy(),ori,d.qvel[3:6].copy(),bool(contact.all()))
    joint.control(t,mission)
    replan = self.ticks%10==0 or self.phase!=mission.phase
    self.phase = mission.phase
    goal_id = model.body_mocapid[model.body('goal').id]
    d.mocap_pos[goal_id] = goal+Rotation.from_euler('z',heading).as_matrix()@model.site('head').pos
    d.mocap_quat[goal_id] = [np.cos(heading/2),0.,0.,np.sin(heading/2)]
    info = dict(force_boundary_bottom=joint.force_boundary_bottom.copy(),force_N=grf.copy(),
        velocity_m_s=joint.velocity.copy(),instantaneous_stiffness_N_m=ctl.cfg['material_stiffness_N_m'],
        material_observer=joint.observer)
    begin=time.perf_counter()
    ctrl_ns=clock()
    command = ctl.update(t,d,mission,contact,grf,joint.soft.copy(),info,replan)
    command_ns=clock()
    if hasattr(self,"p06j_accept") and not self.p06j_accept(self,command):
        return
    d.ctrl[:] = command
    sent_ns=clock()
    latency=time.perf_counter()-begin
    ctl.end_tick(begin_ns,sensed_ns,ctrl_ns,command_ns,sent_ns,replan,d.ctrl,command)
    if replan:
        joint.latest_plan = ctl.latest_plan
    self.trace.append(np.r_[t,d.qpos,d.qvel,d.ctrl,d.actuator_force,d.geom_xpos[self.feet].ravel(),
                          grf.ravel(),ctl.last_force.ravel(),contact,ctl.last_plan['contact'][0],joint.soft,latency])
    if support:
        self.support.append(dict(time=t,dt=DT,bottom=info['force_boundary_bottom'][:,2].copy(),
                xy=info['force_boundary_bottom'][:,:2].copy(),fz=grf[:,2].copy(),soft=joint.soft.copy()))
    for _ in range(10):
        old=float(d.time); serial=joint.ground.event_serial
        if not joint.before_physics(PHYS,self.phase):
            self.stop='physical_material_domain_exit'
            break
        self.footprints.observe(joint,serial)
        mujoco.mj_step(model,d)
        on,actual,invalid,_,_,_ = joint.contacts(contact_state(model,d,self.feet,self.allowed,True),True)
        self.actuation.append(np.r_[d.time,d.qvel[self.aid],d.actuator_force,actual.ravel(),joint.velocity.ravel()])
        joint.after_physics(PHYS,actual)
        joint.observer.completed(old,float(d.time),joint.force_boundary_bottom,joint.velocity,actual[:,2])
        self.work_j += float(np.abs(d.actuator_force*d.qvel[self.aid]).sum())*PHYS
        self.slip_m += float((on*np.linalg.norm(joint.velocity[:,:2],axis=1)).sum())*PHYS
        self.peak_fz = max(self.peak_fz,float(actual[:,2].max()))
        self.force_error_sum += float(np.abs(ctl.last_force[:,2]-actual[:,2]).sum())
        self.force_error_n += 4
        if invalid or d.qpos[2]<.12 or max(abs(ori[:2]))>1.2:
            self.stop='physical_fall/nonfoot'
            break
    self.ticks += 1
    self.max_x=max(self.max_x,float(d.qpos[0]))
    if self.ticks%500==0:
        self.flush()
        save(self.out/'live.json',dict(pid=os.getpid(),steps=joint.physics_steps,physical_s=float(d.time),
                                      decisions=len(ctl.w62_decisions),material_events=joint.ground.event_serial))


def latency(ns):
    x=np.asarray(ns,dtype=float)/1.e6
    if not len(x):return dict(n=0)
    return dict(n=len(x),p50_ms=np.median(x),p95_ms=np.percentile(x,95),
        p99_ms=np.percentile(x,99),max_ms=x.max(),over2ms=int(np.sum(x>2.)),over20ms=int(np.sum(x>20.)))

def timings(rows):
    if not len(rows):return {}
    groups={}
    for name,mask in (("all",np.ones(len(rows),bool)),("replan",rows[:,1]==1),("ordinary",rows[:,1]==0)):
        data=rows[mask]
        groups[name]={k[:-3]:latency(data[:,i]) for i,k in enumerate(TIMES.split()) if i>=2 and
                      (k!="mpc_ns" or name=="replan")}
    return groups

class Closed(p.Factorial):
    feedback_active=False
    saved_due=None

    def begin_tick(self,w):
        self.gate_ns=self.plan_ns=self.schedule_ns=self.wbc_ns=0
        self.start_tick=w.ticks
        start=clock()
        if self.engine is None:
            self.ready=False
            self.infer_ns=0
        else:
            row=self.engine.step(w)
            require(int(row["tick"])==w.ticks,"prediction clock")
            self.ready=bool(row["ready"] and row["fresh"])
            if self.ready:
                j=w.ticks-self.origin
                for channel in self.outputs:
                    if row[channel] is not None:self.outputs[channel][j]=row[channel]
                require(np.isfinite(self.outputs["median"][j]).all(),"invalid force estimate")
                self.ready_mask[j]=True
            self.infer_ns=clock()-start

    def end_tick(self,start,sensed,ctrl,prepared,sent,replan,act,command):
        require(np.array_equal(act,command),"actual d.ctrl write")
        self.costs.append([self.start_tick,int(replan),self.infer_ns,sensed-start,ctrl-sensed,
            prepared-ctrl,self.schedule_ns,self.gate_ns,self.plan_ns,self.wbc_ns,sent-prepared,sent-start])

    def _record_handover_gate(self,t,all_ground,support,measured,solved,released):
        if not self.feedback_active:
            return super()._record_handover_gate(t,all_ground,support,measured,solved,released)
        started=clock()
        super()._record_handover_gate(t,all_ground,support,measured,solved,released)
        ready=bool(self.handover_diagnostics["ready"])
        due=bool(t>=self.next_liftoff-1.e-10)
        native=ready and due
        j=self.start_tick-self.origin
        available=bool(self.ready and j>=20 and self.ready_mask[j-20:j+1].all())
        predicted=bool(available and
            np.all(self.outputs["median"][j-20:j+1,support]>=RISK*self.mass*9.81))
        veto=bool(native and not self.r2_blocked and available and not predicted)
        apply=veto and self.mode=="closed"
        self.candidates.append([self.start_tick,*support,ready,due,native,available,predicted,
                                veto,apply,self.w62_mode in (0,2)])
        if apply:
            # R52 has just computed every original condition and will now test
            # due && ready. Mask due only for that test, then restore the
            # committed earliest time before any MPC or WBC computation.
            self.saved_due=self.next_liftoff
            self.next_liftoff=t+.002
        self.gate_ns=clock()-started

    def _update_schedule(self,t,*args):
        if not self.feedback_active:return super()._update_schedule(t,*args)
        start=clock()
        try:return super()._update_schedule(t,*args)
        finally:
            if self.saved_due is not None:
                self.next_liftoff=self.saved_due
                self.saved_due=None
            self.schedule_ns=clock()-start

    def replan(self,*args):
        start=clock()
        try:return super().replan(*args)
        finally:self.plan_ns=clock()-start

    def wbc(self,*args):
        start=clock()
        try:return super().wbc(*args)
        finally:self.wbc_ns=clock()-start

def select(w,spec):
    rows,counters=p.approach(w,spec)
    if not w.stop and counters["phase"]:
        w.closed_history=np.asarray(w.trace[-66:],dtype=np.float32).copy()
        require(len(w.closed_history)==66,"history length")
        require(np.array_equal(np.rint(w.closed_history[:,0]*500),np.arange(w.ticks-66,w.ticks)),
                "historical clock mismatch")
        np.savez_compressed(w.out.parent/"history.npz",control=w.closed_history)
        if spec.get("reference"):
            older=Path(spec["reference"])
            require(read(older/"parent.json")["stamp"]==p.f.native_stamp(w),"source fingerprint changed")
            with np.load(older/"history.npz") as z:
                require(np.array_equal(w.closed_history[:,:-1],z["control"][:,:-1]),"source trajectory changed")
    return rows,counters

def configure(w,spec,card,arm,tr,a,b):
    c=w.ctl
    c.r2_method=METHOD
    c.mode=arm;c.origin=a
    c.candidates=[];c.costs=[]
    c.feedback_active=True
    c.engine=None
    n=b-a+spec["after_ticks"]
    c.outputs={k:np.full((n,4),np.nan) for k in ("median","lo","hi","contact_prob","sustained_prob")}
    c.ready_mask=np.zeros(n,bool)
    if arm!="native":
        from p04.closed_force import create
        reader="pd9" if arm=="analytic_transfer" else spec["method"]
        c.engine=getattr(w,"p06j_reader",create)(w,seed=MODEL_SEED,history=w.closed_history.copy(),method=reader)
    if arm.endswith("_transfer"):
        from p04.closed_transfer import setup
        setup(w)
    w.step=types.MethodType(timed_step,w)
    return evaluate


def confusion(truth,pred):
    t=np.asarray(truth,bool);z=np.asarray(pred,bool)
    return dict(n=len(t),tp=int((t&z).sum()),fp=int((~t&z).sum()),tn=int((~t&~z).sum()),fn=int((t&~z).sum()))

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    c=w.ctl
    result=p.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    a,b=doc["window"]
    times=np.asarray(c.costs,dtype=np.int64).reshape(-1,12)
    g=np.asarray(c.candidates,dtype=np.int64).reshape(-1,11)
    require(len(g)==len(c.f03_gate),"gate log")
    if doc["completed"]:require(len(times)==len(g)==len(ctrl)==len(tr),"clock count")
    np.savez_compressed(w.out/"feedback.npz",cost_ns=times,time_fields=TIMES,candidates=g,
        candidate_fields=CANDIDATES,ready=c.ready_mask,**c.outputs)
    base=(g[:,0]>=b)&(g[:,5]==1)
    requested=g[:,8]==1;applied=g[:,9]==1
    launches=[tick(e["time_s"]) for e in doc["contacts"] if e["kind"]=="liftoff_committed"]
    require(not np.any(applied&~base),"native gate bypass")
    require(np.array_equal(g[(g[:,5]==1)&~applied,0],np.array(launches)),"native launch lineage")
    def first(flag):
        k=np.flatnonzero(flag)
        return int(g[k[0],0]) if len(k) else None
    result.update(latency=timings(times),full_tick_count=len(times),native_authorizations=int(base.sum()),
        would_veto=int(requested.sum()),vetoed=int(applied.sum()),first_would_veto=first(requested),
        first_veto=first(applied),actual_launches=len(launches),feedback_sha256=sha(w.out/"feedback.npz"),
        observed_window={},policy=METHOD,model=None if c.engine is None else c.engine.meta)
    for limit in (.10,RISK):
        truth=[];med=[];low=[];allowed=[];future=[];future10=[]
        for k in np.flatnonzero(base&(g[:,6]==1)):
            pair=g[k,1:3]
            if k<21 or len(raw)<10*k:continue
            th=limit*c.mass*9.81
            truth.append(bool((raw[10*k-201:10*k,pair]>=th).all()))
            med.append(bool((c.outputs["median"][k-20:k+1,pair]>=th).all()))
            low.append(bool((c.outputs["lo"][k-20:k+1,pair]>=th).all()))
            allowed.append(not applied[k])
            if len(raw)>=10*k+201:
                future.append(bool((raw[10*k:10*k+201,pair]>=th).all()))
                if not applied[k]:future10.append(future[-1])
        result["observed_window"][str(limit)]=dict(median=confusion(truth,med),
            q10=confusion(truth,low) if c.mode!="analytic_transfer" else None,
            permitted_without_past_support=sum(ok and not t for t,ok in zip(truth,allowed)),
            complete_forward_windows=len(future),future_failures=len(future)-sum(future),
            launches_observed_forward=len(future10),launched_without_forward_support=len(future10)-sum(future10))
    if c.mode.endswith("_transfer"):
        from p04.closed_transfer import finish
        result["transfer"]=finish(w)
    return result

def compare(old,new,cut):
    checks={};diffs={}
    def check(name,x,y,step=2.,offset=0.):
        n=min(len(x),len(y))
        checks[name]=bool(len(x)>=cut*int(round(2/step)) and len(y)>=cut*int(round(2/step))
            and np.array_equal(x[:int(cut*2/step)],y[:int(cut*2/step)]))
        if not n:return
        err=abs(x[:n].astype(float)-y[:n].astype(float)).reshape(n,-1).max(1)
        idx=np.flatnonzero(err>1.e-9)
        diffs[name]=dict(max_abs=err.max(),first_ms=None if not len(idx) else float(idx[0]*step+offset))
    with np.load(old/"signals.npz") as x,np.load(new/"signals.npz") as y:
        for key in ("trace","external","measured","schedule","omega","omega_world","rpy","gate","applied_ctrl"):
            check(key,x[key],y[key])
        for key in ("raw_fz","material_soft"):check(key,x[key],y[key],.2,.2)
    with np.load(old/"trajectory.npz") as x,np.load(new/"trajectory.npz") as y:
        check("plant",x["control"][:,:-1],y["control"][:,:-1])
    fields=["time","mapped_u","force","qacc","planned_contact"]
    x=packet(old/"w55-f","control-*.npz",fields);y=packet(new/"w55-f","control-*.npz",fields)
    for key,l,r in zip(fields,x,y):check(key,l,r)
    return dict(cut=cut,fields=checks,passed=all(checks.values()),observed_differences=diffs)

def verify(status,path,arm,card,row):
    spec=status["spec"];name=card+"-"+arm
    if not row.get("completed") or not row.get("hard") or row["hard"]["bad_ticks"] or row["input_margin_rad"]<0:
        return "incomplete_or_constraint_failure"
    if row.get("hold_violation"):return "unauthorized_action"
    if arm=="native":return
    reference=Path(spec["reference"]) if spec.get("reference") else path
    old=reference/(card+"-native")
    cut=row["ticks"]
    if arm=="closed":
        shadow=Path(spec["shadow"])/(card+"-shadow")
        old_row=read(shadow/"result.json")
        require(old_row["first_would_veto"]==row["first_veto"],"veto not reproduced")
        if row["first_veto"] is not None:cut=row["first_veto"]-row["window"][0]
        with np.load(shadow/"feedback.npz") as x,np.load(path/name/"feedback.npz") as y:
            for k in ("median","lo","hi","sustained_prob","contact_prob","ready"):
                require(np.array_equal(x[k][:cut+1],y[k][:cut+1],equal_nan=True),"model prefix "+k)
    if arm.endswith("_transfer"):
        start=row["transfer"]["first_nonzero"]
        cut=row["ticks"] if start is None else start-row["window"][0]
        require(0<=cut<=row["ticks"],"transfer activation clock")
        if start is not None:
            with np.load(old/"signals.npz") as z,np.load(path/name/"signals.npz") as q:
                delta=abs(z["applied_ctrl"][cut]-q["applied_ctrl"][cut])
            status.setdefault("activation",{})[arm]=dict(first_reference_tick=start,
                pre_intervention_ticks=cut,ctrl_delta_at_first_N_change_rad=float(delta.max()),
                actual_at_first_changed=bool(np.any(delta>1.e-9)),same_parent_verified=True)
        with np.load(reference/(card+"-shadow")/"feedback.npz") as left,np.load(path/name/"feedback.npz") as right:
            if arm=="learned_transfer":
                for k in ("median","lo","hi","sustained_prob","contact_prob","ready"):
                    require(np.array_equal(left[k][:cut+1],right[k][:cut+1],equal_nan=True),
                        "transfer matched student history "+k)
    status["checks"][name]=compare(old,path/name,cut)
    if not status["checks"][name]["passed"]:return "prefix_mismatch"
    if arm=="shadow":
        require(row["vetoed"]==0 and row["model"]["initial_observations"]>=65,"invalid shadow")
    return None

def source(id):
    ticket=read(POOL/"jobs"/(id+".json"))
    path=Path(ticket["runtime"])/"work/p04"/id
    require(ticket["job"]==id and ticket["state"]=="ended" and ticket["exit_code"]==0,"old ticket")
    d=read(path/"result.json")
    require(d["id"]==id and d["status"]=="complete" and d["checks"][CARD+"-shadow"]["passed"],
            "shadow parity not established")
    return path,d

def design(mode,i,method):
    require(method in ("student","temporal9") and mode in ("shadow","closed","transfer"),"mode")
    require(mode!="transfer" or method=="student","one matched PD9 and student transfer comparison")
    spec=p.design(i)
    common=f"P04-dev-CLshadowR-{i:02d}"
    extra="" if method=="student" else "-T9"
    label="CL"+mode+"R"+extra
    reference=None;shadow=None
    if mode!="shadow" or extra:
        reference,_=source(common)
    if mode=="closed":
        shadow,gate=source(f"P04-dev-CLshadowR{extra}-{i:02d}")
        require(gate["spec"]["method"]==method,"wrong model")
    arms=(("native","shadow") if not extra else ("shadow",)) if mode=="shadow" else (mode,)
    if mode=="transfer":arms=("analytic_transfer","learned_transfer")
    spec.update(specimen=807100+i,seed=807200+i,group=label,protocol="P04-dev-"+label,
        method=method,arms=arms,cards={CARD:250},require_moving_prior=True,
        reference=str(reference) if reference else None,shadow=str(shadow) if shadow else None,
        veto_rule="native ready AND due, after release only, add 21 causal readings per support foot >=20% BW",
        clock="CPU after mj_forward through actual d.ctrl assignment. No mj_step. No latency admission criterion.")
    return spec

def main():
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 lease")
    torch.set_num_threads(1)
    mode=sys.argv[1];i=int(sys.argv[2]);method=sys.argv[3] if len(sys.argv)>3 else "student"
    spec=design(mode,i,method)
    control=Closed
    if mode=="transfer":
        from p04.closed_transfer import Transfer
        class Controlled(Transfer,Closed):pass
        control=Controlled
    dest=p.OUT/f"{spec['protocol']}-{i:02d}"
    dest.mkdir(parents=True,exist_ok=False)
    d=p.execute(spec,dest,control=control,configure=configure,select=select,verify=verify)
    d["unissued"]=d["planned"]-len(d["rows"])
    save(dest/"status.json",d)
    save(dest/"result.json",d)

if __name__=="__main__":main()

