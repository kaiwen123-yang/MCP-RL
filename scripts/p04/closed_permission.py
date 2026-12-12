"""P04 permit 05. Protect every unbound handover. No bypass of B0 or WBC.
The old free-running and student-veto-only trajectories remain the comparators.
"""
import os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from p04 import native_p1 as p,closed_native as cl,closed_joint as joint
from p02x.resident import POOL
from p03.f_clock import require,sha,tick
from w62.motion.world import read,save

CARD=cl.CARD
PPO="ppo_student_prep"
ARMS=("native",PPO,"closed")
FIELDS=("tick pre_mode pre_commit_count additional_protection changed prior_due prior_transfer_start "
        "prior_transfer_fraction edited_due edited_transfer_start edited_transfer_fraction in_flight "
        "post_mode post_commit_count permitted_launch launched")

def old(i):
    base,d=cl.source(f"P04-dev-CLshadowR-{i:02d}")
    job=f"P04-dev-CLclosedR-{i:02d}"
    lease=read(POOL/"jobs"/(job+".json"))
    require(lease["job"]==job and lease["state"]=="ended" and lease["exit_code"]==0,"closed source")
    gate=Path(lease["runtime"])/"work/p04"/job
    prior=read(gate/"result.json")
    require(prior["id"]==job and prior["status"]=="complete" and prior["checks"][CARD+"-closed"]["passed"],
            "closed receipt")
    require(read(gate/"parent.json")["stamp"]==read(base/"parent.json")["stamp"],"inconsistent sources")
    result={}
    for arm,root,rec in (("native",base,d),("closed",gate,prior)):
        path=root/(CARD+"-"+arm);row=read(path/"result.json")
        require(sha(path/"signals.npz")==row["clock_sha256"]==rec["rows"][path.name]["clock_sha256"],
                "source signals")
        require(row["unbound_lift_ticks"]==([6131] if arm=="native" else [6137]),"wrong 05 source")
        result[arm]=dict(path=str(path),receipt_sha=sha(path/"result.json"),
            unbound=row["unbound_lift_ticks"],success=row["success"],net_m=row["directed_progress_m"])
    return base,result

def design(i):
    require(i==5,"only registered 05")
    base,prior=old(i)
    spec=p.design(i)
    spec.update(specimen=807100+i,seed=807200+i,group="CLpermit",protocol="P04-dev-CLpermit",
        cards={CARD:250},arms=ARMS,reference=str(base),previous=prior,method="student",model_seed=7651,
        policy_seed=6201,require_moving_prior=True,action="only B0 accepted movement orders authorize lift",
        scope="Retain the release-phase reset-only rule, then hold every uncommitted handover at least "
        "one tick forward and clear only its unbound ramp. Existing swings, searches and commitments continue.",
        comparison="native, student-prepared plus frozen PPO, student veto if reachable in corrected native")
    return spec

class Permission(joint.Joint):
    live_permission=False
    def _update_schedule(self,t,*args):
        if not self.live_permission:return super()._update_schedule(t,*args)
        before=p.state(self)
        mode=self.w62_mode
        n=len(self.w62_decisions)
        protect=mode is None and not self.r2_pending
        existing=[(j,s,s["landing"].copy(),s["end"]) for j,s in enumerate(self.swing)
                  if s is not None and self.event_mode[j] in ("swing","search")]
        if protect:
            self.next_liftoff=max(self.next_liftoff or t,t+.002)
            self.transfer_start=None
            self.transfer_fraction=0.
        edited=p.state(self)
        changed=before!=edited
        current=self.last_liftoff
        result=super()._update_schedule(t,*args)
        launched=self.last_liftoff!=current
        if mode in (0,2) and not launched:
            require(len(self.w62_decisions)==n and self.w62_mode==mode and
                self.next_liftoff==before[0] and np.array_equal(self.w62_action,self.w62_decisions[-1]["action"]),
                "changed outstanding commitment")
        for leg,s,point,end in existing:
            require(np.array_equal(s["landing"],point) and s["end"]==end,"in-flight path mutated")
        self.permissions.append([tick(t),-1 if mode is None else mode,n,protect,changed,*before,*edited,
            len(existing),-1 if self.w62_mode is None else self.w62_mode,len(self.w62_decisions),
            self.candidates[-1][10],launched])
        return result

    def _start_swing(self,t,leg,*args):
        if self.live_permission:
            require(self.w62_mode in (0,2) and self.w62_decisions,"uncommitted swing")
            order=self.w62_decisions[-1]
            require(order["mode"]==self.w62_mode and leg in order["pair"] and
                np.array_equal(order["action"],self.w62_action) and
                abs(order["time_s"]+order["action"][3]-self.w62_next_decision)<1e-9 and
                t>=self.w62_next_decision-1e-10 and self.handover_diagnostics["ready"],
                "no accepted B0 order or native authorization")
        return super()._start_swing(t,leg,*args)

def configure(w,spec,card,arm,tr,a,b):
    if arm==PPO:joint.configure(w,spec,card,arm,tr,a,b)
    else:cl.configure(w,spec,card,arm,tr,a,b)
    w.ctl.live_permission=True
    w.ctl.permissions=[]
    return evaluate

def screening(w,doc):
    # No policy is read by the native controller. Replay the corrected branch
    # only after physical closure to avoid a redundant intervention trajectory.
    from p04.closed_force import load,ClosedForce
    a,b=doc["window"]
    with np.load(w.out/"feedback.npz") as z:gate=z["candidates"]
    with np.load(w.out/"trajectory.npz") as z:plant=z["control"]
    with np.load(w.out/"signals.npz") as z:u=z["applied_ctrl"]
    engine=ClosedForce(*load("student",7651),a,w.closed_history.copy())
    data=SimpleNamespace()
    world=SimpleNamespace(data=data)
    pred=[];tests=[]
    for k,row in enumerate(plant):
        world.ticks=a+k
        data.time=float(row[0]);data.qpos=row[1:20];data.qvel=row[20:38]
        data.ctrl=u[k-1] if k else w.closed_history[-1,38:50]
        y=engine.step(world)
        require(y["ready"] and y["fresh"],"unavailable causal estimate")
        pred.append(y["median"])
        if gate[k,5] and a+k>=b:
            pair=gate[k,1:3]
            margin=np.asarray(pred[-21:])[:,pair].min()-cl.RISK*w.ctl.mass*9.81
            tests.append([a+k,*pair,float(margin),int(margin<0.)])
    np.savez_compressed(w.out/"permit-shadow.npz",median=np.asarray(pred),tests=np.asarray(tests).reshape(-1,5))
    return dict(candidates=len(tests),would_veto=sum(e[-1] for e in tests),
        first_would_veto=next((e[0] for e in tests if e[-1]),None),model=engine.meta,
        digest=sha(w.out/"permit-shadow.npz"))

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    fn=joint.evaluate if doc["arm"] in joint.ARMS else cl.evaluate
    result=fn(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    log=np.asarray(w.ctl.permissions,float).reshape(-1,16)
    if doc["completed"]:require(len(log)==len(tr),"permission count")
    require(not np.any((log[:,1]!=-1)&(log[:,3]>0)) and
            not np.any((log[:,14]==0)&(log[:,15]>0)),"unauthorized change or lift")
    np.savez_compressed(w.out/"permissions.npz",fields=FIELDS,log=log)
    acts=read(w.out/"b0-decisions.json")
    launches=[e for e in doc["contacts"] if e["kind"]=="liftoff_committed"]
    by_id={e["commit_id"]:e for e in launches}
    require(None not in by_id and len(by_id)==len(launches),"default or repeated order")
    orders=[]
    for event in doc["commits"]:
        i=event["commit_id"];d=acts[i-1];x=by_id.get(i)
        require(tick(d["time_s"])==tick(event["t"])>=doc["window"][1] and
            d["pair"]==event["pair"] and d["mode"]==event["b0_mode"] and
            d["action"]==event["action"],"B0 audit")
        if x:
            require(x["commit_tick"]==tick(d["time_s"]) and x["consumed_mode"]==d["mode"] and
                abs(x["committed_due_s"]-d["time_s"]-d["action"][3])<1.e-8,"commit changed")
        orders.append(dict(id=i,decision=d,actual_lift=None if x is None else x["time_s"],
            target_ids=None if x is None else x["target_event_ids"]))
    require(set(by_id)<=set(e["id"] for e in orders),"unidentified order")
    save(w.out/"permissions.json",dict(orders=orders,launches=launches))
    first=np.flatnonzero(log[:,4])
    result["permission"]=dict(protected_ticks=int(log[:,3].sum()),changed_ticks=len(first),
        first_change_tick=int(log[first[0],0]) if len(first) else None,
        in_flight_ticks=int((log[:,11]>0).sum()),orders=len(orders),bound_lifts=len(launches),
        order_sha=sha(w.out/"permissions.json"),trace_sha=sha(w.out/"permissions.npz"))
    if doc["arm"]=="native" and doc["completed"]:result["screen"]=screening(w,doc)
    return result


def verify(status,path,arm,card,row):
    here=path/(card+"-"+arm)
    spec=status["spec"]
    if row.get("hold_violation") or row["unbound_lift_ticks"]:return "permission_mismatch"
    if not row.get("hard") or row["hard"]["bad_ticks"] or row.get("input_margin_rad",-1.)<0:
        return "constraint_failure"
    if not row["completed"]:return "incomplete"
    origin=row["window"][0]
    native=path/(card+"-native")
    def comparison(label,old,first):
        cut=row["ticks"] if first is None else first-origin
        require(0<=cut<=row["ticks"],"comparison clock")
        info=cl.compare(old,here,cut)
        info.update(reference=str(old),first_permitted_difference=first,
            shared_history=True,pre_change_observed=cut>0)
        status["checks"][label]=info
        return info["passed"]
    if arm in ("native","closed"):
        earlier=Path(spec["previous"][arm]["path"])
        first=row["permission"]["first_change_tick"]
        if not comparison(arm+"_vs_previous",earlier,first):return "original_prefix_mismatch"
    if arm=="closed":
        screen=read(native/"result.json")["screen"]
        require(screen["first_would_veto"]==row["first_veto"],"live veto clock changed")
        cut=row["first_veto"]-origin
        with np.load(native/"permit-shadow.npz") as z,np.load(here/"feedback.npz") as y:
            require(np.array_equal(z["median"][:cut+1],y["median"][:cut+1]),"veto estimate prefix")
        if not comparison("closed_vs_permitted_native",native,row["first_veto"]):return "veto_prefix_mismatch"
    if arm==PPO:
        moments=[x for x in (row["transfer"]["first_nonzero"],row["first_policy_tick"]) if x is not None]
        if not comparison("ppo_prep_vs_permitted_native",native,min(moments,default=None)):
            return "policy_prefix_mismatch"
        screen=read(native/"result.json")["screen"]
        status["veto_screen"]=screen
        if not screen["would_veto"]:
            status["equivalent"]=dict(closed="native",reason="Every authorized native tick passes student support")
            return "equivalent_no_veto"

def main():
    require(os.getenv("W61_SLOTS") and os.getenv("CODEX_HOOK")=="0","W61 required")
    torch.set_num_threads(1)
    i=int(sys.argv[1])
    spec=design(i)
    out=p.OUT/f"{spec['protocol']}-{i:02d}"
    out.mkdir(parents=True,exist_ok=False)
    result=p.execute(spec,out,control=Permission,select=cl.select,configure=configure,verify=verify)
    result["unissued"]=result["planned"]-len(result["rows"])
    save(out/"status.json",result)
    save(out/"result.json",result)

if __name__=="__main__":main()

