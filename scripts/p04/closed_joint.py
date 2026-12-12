"""P04 joint policy and physical feedback. No direct joint commands from RL.
All branches pass through the existing B0 commit, native contact admission,
native force MPC, 190-row WBC and the actual simulated control port.
"""
import os,sys
from pathlib import Path
import numpy as np
import torch
from p04 import closed_native as cl,native_p1 as p
from p04.closed_transfer import Transfer
from p03.f_clock import require,sha,tick
from p02x.resident import POOL
from w62.motion.world import read,save

CARD=cl.CARD
# actor, force input to actor, estimator, differential WBC reference, extra veto
ARMS={
    "ppo_native":("ppo","native","student",False,False),
    "ppo_student":("ppo","median_z","student",False,False),
    "ppo_student_prep":("ppo","median_z","student",True,False),
    "ppo_pd9":("ppo","median_z","pd9",False,False),
    "ppo_pd9_prep":("ppo","median_z","pd9",True,False),
    "ppo_joint":("ppo","median_z","student",True,True),
    "fixed_pd9_prep":("fixed","native","pd9",True,False),
    "fixed_student_prep":("fixed","native","student",True,False),
}

class Joint(Transfer,cl.Closed):
    joint_veto=False
    def _record_handover_gate(self,*args):
        if not self.joint_veto:return super()._record_handover_gate(*args)
        mode=self.mode
        try:
            # The transfer acts only while blocked. After release this
            # tests every original gate before the additional veto.
            self.mode="closed"
            return super()._record_handover_gate(*args)
        finally:self.mode=mode

def reference(i):
    baseline,doc=cl.source(f"P04-dev-CLshadowR-{i:02d}")
    job=f"P04-dev-CLtransferR-{i:02d}"
    q=POOL/"jobs"/(job+".json")
    ticket=read(q)
    require(ticket["job"]==job and ticket["state"]=="ended" and ticket["exit_code"]==0,"transfer lease")
    source=Path(ticket["runtime"])/"work/p04"/job
    data=read(source/"result.json")
    require(data["id"]==job and data["status"]=="complete" and len(data["rows"])==2 and
        all(v["passed"] for v in data["checks"].values()),"transfer completion")
    require(read(source/"parent.json")["stamp"]==read(baseline/"parent.json")["stamp"],"COW reference mismatch")
    reuse={}
    for root,entry in ((baseline,doc),(source,data)):
        for key,r in entry["rows"].items():
            require(r["clock_sha256"]==sha(root/key/"signals.npz"),"modified comparison")
            reuse[key]=dict(path=str(root/key),receipt_sha256=sha(root/key/"result.json"),
                completed=r["completed"],success=r.get("success"),motion=r.get("directed_progress_m"),
                nonzero_reference_ticks=r.get("transfer",{}).get("nonzero_applied",0))
    return baseline,reuse

def design(i):
    require(i in (0,5,2,7),"unregistered joint parent")
    spec=p.design(i)
    spec.update(specimen=807100+i,seed=807200+i,group="CLjoint",protocol="P04-dev-CLjoint",
        cards={CARD:250},require_moving_prior=True,policy_seed=6201,model_seed=cl.MODEL_SEED,
        method="student",reference=None,reuse={},action="B0 legal transfer only; no joint-space residual",
        transfer_during="blocked, uncommitted",veto_during="after release and all original gate bits",
        policy_force="only vertical force at the high-level input may change")
    if i in (0,5):
        baseline,reuse=reference(i)
        spec.update(reference=str(baseline),reuse=reuse,arms=tuple(ARMS)[:6])
    else:
        spec.update(arms=("fixed_pd9_prep","fixed_student_prep","ppo_pd9_prep","ppo_student_prep"))
    spec["arm_contracts"]={arm:ARMS[arm] for arm in spec["arms"]}
    return spec

def configure(w,spec,card,arm,tr,a,b):
    actor,force_mode,estimator,prep,veto=ARMS[arm]
    mode=("analytic_transfer" if estimator=="pd9" else "learned_transfer") if prep else "shadow"
    cl.configure(w,dict(spec,method=estimator),card,mode,tr,a,b)
    c=w.ctl
    c.joint_veto=veto
    c.hybrid_label=actor
    c.joint_origin_count=len(c.w63_runner.events)
    if actor=="ppo":
        from p04 import closed_policy
        original=c.w63_runner
        closed_policy.install(w,seed=spec["policy_seed"],method="ppo",force_mode=force_mode)
        require(original is c.w63_runner,"replace proposal hook only, not owner of existing commitment")
    return evaluate

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    c=w.ctl
    arm=doc["arm"]
    actor,force_mode,estimator,prep,veto=ARMS[arm]
    out=cl.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    if estimator=="pd9":
        for item in out["observed_window"].values():item["q10"]=None
    if actor=="ppo":
        from p04 import closed_policy
        out["hybrid_rl"]=closed_policy.finish(w)
        logs=read(w.out/"policy.json")["events"]
        require(len(logs)==len(doc["commits"]),"logged policy not consumed")
        columns=[63,66,69,72];deltas=[]
        for evt,entry in zip(logs,doc["commits"]):
            k=evt["tick"]-doc["window"][0]
            measured=np.asarray(entry["actual_force_N"])
            predicted=c.outputs["median"][k]
            used=measured if force_mode=="native" else predicted
            require(np.array_equal(used,evt["actor_force_z_N"]) and
                    np.array_equal(np.asarray(evt["obs"])[columns],used.astype(np.float32)),
                    "W62 force-channel identity")
            require(np.array_equal(measured,c.ir_forces[k]),"native force mutated")
            deltas.append(float(np.max(np.abs(used-measured))))
        out.update(policy_force_verified=len(logs),max_actor_z_delta_N=max(deltas,default=None),
            changed_force_inputs=sum(x>1.e-9 for x in deltas))
    # Validate actual transfer consumption independently of the actor log.
    commits=doc["commits"]
    episodes=c.w63_runner.events[c.joint_origin_count:]
    proposals=[x for x in episodes if x.get("event")=="option_issued"]
    acts=read(w.out/"b0-decisions.json")
    lifts=[x for x in doc["contacts"] if x["kind"]=="liftoff_committed"]
    actual={e["commit_id"]:e for e in lifts if e["commit_id"] is not None}
    require(len(actual)==sum(e["commit_id"] is not None for e in lifts),"duplicate B0 consumption")
    lineage=[]
    for commit in commits:
        cid=commit["commit_id"];record=acts[cid-1];e=actual.get(cid)
        require(record["pair"]==commit["pair"] and tick(record["time_s"])==tick(commit["t"])
                and np.array_equal(record["action"],commit["action"]),"B0 proposal consumption")
        if e:
            require(e["commit_tick"]==tick(commit["t"]) and e["consumed_mode"]==record["mode"]
                    and e["handover"]["ready"],"committed action changed")
        lineage.append(dict(id=cid,issued=tick(commit["t"]),mode=record["mode"],pair=record["pair"],
           action=record["action"],lift=tick(e["time_s"]) if e else None,
           target_ids=e["target_event_ids"] if e else [],pending=e is None and record["mode"]!=1))
    require(not any(k["issued"]<doc["window"][1] for k in lineage),"forbidden new B0 submission")
    save(w.out/"consumption.json",dict(actor=actor,force_mode=force_mode,estimator=estimator,
        transfer=prep,extra_veto=veto,commits=lineage,issued=proposals))
    out.update(proposal_count=len(proposals),b0_count=len(lineage),b0_swing_count=len(actual),
        hold_count=sum(v["mode"]==1 for v in lineage),
        first_policy_tick=lineage[0]["issued"] if actor=="ppo" and lineage else None,
        consumption_sha256=sha(w.out/"consumption.json"))
    return out

def compare_parent(status,folder,arm,card,row):
    spec=status["spec"]
    key=card+"-"+arm
    actor,force_mode,estimator,prep,veto=ARMS[arm]
    if row.get("hold_violation"):return "permission_mismatch"
    if row.get("hard") and row["hard"]["bad_ticks"]:return "constraint_failure"
    if row.get("input_margin_rad",-1.)<0:return "port_failure"
    if actor=="ppo" and not row["b0_count"]:return "no_high_level_choice"
    if prep and not row["transfer"]["nonzero_applied"]:return "no_transfer_authority"
    if arm=="ppo_joint":
        target=folder/(card+"-ppo_student_prep")
        expected=read(target/"result.json")["first_would_veto"]
        if row["first_veto"]!=expected:return "veto_clock_mismatch"
        changed=expected
    elif actor=="fixed":
        if estimator=="pd9":return None
        target=folder/(card+"-fixed_pd9_prep")
        other=read(target/"result.json")
        edits=[v["transfer"]["first_nonzero"] for v in (row,other)]
        changed=min((x for x in edits if x is not None),default=None)
    else:
        if spec["reuse"]:
            suffix="native" if not prep else ("analytic_transfer" if estimator=="pd9" else "learned_transfer")
            target=Path(spec["reuse"][card+"-"+suffix]["path"])
        else:
            target=folder/(card+"-fixed_"+estimator+"_prep")
        changed=row["first_policy_tick"]
    reference=read(target/"result.json")
    # Even if no command can be issued, preserve the shared observed prefix.
    cut=min(row["ticks"],reference["ticks"]) if changed is None else changed-row["window"][0]
    require(cut>=0,"negative intervention time")
    match=cl.compare(target,folder/key,cut)
    match.update(comparator=target.name,first_allowed_change=changed,
        shared_parent=True,pre_change_observed=cut>0)
    status["checks"][key]=match
    if not match["passed"]:return "joint_prefix_mismatch"
    if arm in ("ppo_student","ppo_pd9","ppo_student_prep","ppo_pd9_prep"):
        common=folder/(card+"-"+("ppo_native" if arm in ("ppo_student","ppo_pd9") else
            ("ppo_student" if arm=="ppo_student_prep" else "ppo_pd9")))
        if (common/"result.json").is_file():
            other=read(common/"result.json")
            first=row["transfer"]["first_nonzero"] if prep else row["first_policy_tick"]
            k=first-row["window"][0] if first is not None else min(row["ticks"],other["ticks"])
            second=cl.compare(common,folder/key,k)
            status["checks"][key+"-vs-"+common.name]=second
            if not second["passed"]:return "within_actor_prefix_mismatch"
    if arm in ("ppo_student","ppo_pd9") and spec["reuse"]:
        baseline=read(folder/(card+"-ppo_native")/"policy.json")["events"][0]
        test=read(folder/key/"policy.json")["events"][0]
        changed=np.flatnonzero(np.asarray(baseline["obs"])!=np.asarray(test["obs"]))
        require(baseline["tick"]==test["tick"] and set(changed)<=set([63,66,69,72]),
            "unmatched actor input at first decision")
        status.setdefault("first_proposal",{})[arm]=dict(tick=test["tick"],changed_columns=changed,
            base_mode=baseline["mode"],mode=test["mode"],base_action=baseline["action"],
            action=test["action"],max_action_delta=float(abs(np.asarray(baseline["action"])-test["action"]).max()))
    if arm=="ppo_pd9_prep" and spec["reuse"]:
        target=read(folder/(card+"-ppo_student_prep")/"result.json")
        if target.get("first_would_veto") is None or not target.get("completed"):
            status["skipped_joint"]="no eligible extra veto or incomplete reference"
            return "no_joint_effect"
    return None

def main():
    require(os.getenv("W61_SLOTS") and os.getenv("CODEX_HOOK")=="0","W61 lease required")
    torch.set_num_threads(1)
    i=int(sys.argv[1])
    spec=design(i)
    dest=p.OUT/f"{spec['protocol']}-{i:02d}"
    dest.mkdir(parents=True,exist_ok=False)
    d=p.execute(spec,dest,control=Joint,configure=configure,select=cl.select,verify=compare_parent)
    d["unissued"]=d["planned"]-len(d["rows"])
    save(dest/"status.json",d);save(dest/"result.json",d)

if __name__=="__main__":main()

