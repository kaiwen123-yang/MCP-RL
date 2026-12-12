"""P2R applies the postulated entry criterion before the fork. No new 00/15.
Every source, motion and candidate uses the same unmodified WBC and explicit
closed-endpoint FP64 command encoding. Only unbiased channels are eligible.
"""
import sys
from pathlib import Path
import numpy as np
from p04 import native_p1 as p, native_p2 as pilot, native_continue as dispatch
from p04.native_continue_r import PILOT_TREE,legacy_guard,revised_decision,BASELINE
from p04.native_precision import encode,row_proof
from p04.native_follow import isolate as isolated_port
from p03.f_clock import require,tick,sha
from p04.native_review import packet

GO="go_only"

class Revised(pilot.Coupled):
    go_replan=False

    def replan(self,t,data,mq,mission):
        self.go_replan=self.r2_method==GO and self.r2_blocked and self.w62_mode is None
        try:return super().replan(t,data,mq,mission)
        finally:self.go_replan=False

    def _forecast_events(self,t,end_time,mq,mission):
        if not self.go_replan:return super()._forecast_events(t,end_time,mq,mission)
        # Exactly C's legal next-observation timing in the MPC forecast only.
        # Existing commitments remain on G, isolating the 70 vs 72 ms effect.
        saved=self.next_liftoff
        try:
            self.next_liftoff=max(saved or t,t+.072)
            self.go_edits.append((tick(t),saved,self.next_liftoff))
            return super()._forecast_events(t,end_time,mq,mission)
        finally:self.next_liftoff=saved

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        z,stats=super()._solve(P,q,A,lo,hi,kind,t,warm)
        if kind=="wbc":self.precision_problem=(t,A,lo,hi,z,stats)
        return z,stats

    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        require(self.p04_bias is None,"P2R has no position bias")
        u=super().update(t,data,mission,contact,grf,soft,material_info,replan)
        box=self.model.actuator_ctrlrange
        prior=self.p04_pending if hasattr(self,"p04_pending") else None
        if prior is not None:
            require(np.array_equal(data.ctrl,prior),"prior command readback failed")
        try:nominal,final,edits=encode(u,np.zeros(12),box)
        except ValueError:
            p.save(self.out/"precision-rejected.json",dict(tick=tick(t),mapped=u,raw=u,bounds=box))
            raise
        if edits:
            proof=row_proof(self,t,data,u,nominal)
            item=dict(tick=tick(t),edits=edits,mapped=u,encoded=nominal,bias=np.zeros(12),
                proposed=u,applied=final,bounds=box,**proof)
            if getattr(self,"port_folder",None)!=self.out:
                self.port_folder=self.out
                self.changes=[]
            self.changes.append(item)
            p.save(self.out/"precision.json",dict(changes=self.changes))
        self.p04_pending=final.copy()
        return final

def inspect_port(w,folder,a,ctrl,hard):
    box=w.model.actuator_ctrlrange
    check=(folder/"precision.json")
    rows=p.read(check)["changes"] if check.is_file() else []
    for item in rows:
        j=item["tick"]-a
        require(j>=0 and j<len(ctrl) and np.array_equal(np.asarray(item["applied"]),ctrl[j]),
                "encoded command not read back")
    require(np.all((ctrl>=box[:,0])&(ctrl<=box[:,1])),"physical command out of range")
    require(not rows or hard and not hard["bad_ticks"],"hard row failure after precision mapping")
    return dict(precision_changes=len(rows),max_ulp=max(
        (e["ulps"] for item in rows for e in item["edits"]),default=0),
        port_verified=bool(hard and not hard["bad_ticks"] and hard["samples"]==len(ctrl)))

def select(w,spec):
    initial=w.ticks
    history,counts=p.approach(w,spec)
    if w.stop or not counts["phase"]:return history,counts
    require(len(history)>=100 and np.all(np.asarray(history[-100:])[:,1]>=.05),"entry window changed")
    checks={}
    for label,a in (("support",0),("approach",initial)):
        folder=w.out.parent/label
        if label=="approach":w.flush()
        if (folder/"precision.json").is_file():
            if label=="approach":w.save_trajectory()
            rec=p.f.hard_rows(folder,w.model)
            with np.load(folder/"trajectory.npz") as z:
                # Stored approach trajectory is FP32. The FP64 value was
                # checked online at the next controller invocation.
                ctrl=z["control"][:,38:50]
                for item in p.read(folder/"precision.json")["changes"]:
                    j=item["tick"]-a
                    require(j>=0 and j<len(ctrl) and
                            np.array_equal(ctrl[j],np.asarray(item["applied"],"f4")),"source readback")
            require(not rec["bad_ticks"],"source precision hard rows")
            checks[label]=rec
    p.save(w.out.parent/"precision-source.json",dict(checks=checks,first_qualified_tick=w.ticks))
    return history,counts

def configure(w,spec,card,arm,tr,a,b):
    pilot.configure(w,spec,card,arm,tr,a,b)
    w.ctl.go_edits=[]
    return evaluate

def compare_go(path,doc,spec):
    ref=path.parent/(doc["duration"]+"-guard")
    a,b=doc["window"]
    first=[a]
    for folder in (ref,path):
        r=p.read(folder/"raw-result.json")
        require(r["window"]==[a,b] and r["parent_sha256"]==doc["parent_sha256"],"G pairing")
        if spec["entry"]=="precommitted_before_swing":
            first.append(next((tick(e["time_s"]) for e in r["contacts"] if e["kind"]=="liftoff_committed"
                     and e["commit_tick"] is not None and e["commit_tick"]<a),b))
    start=max(first)
    def delta(x,y,times):
        if not len(times):return None
        # Force limits may be infinite for a rigid contact. Compare finite
        # availability separately so infinity-infinity never enters the score.
        inf=(np.isfinite(x)!=np.isfinite(y)).reshape(len(times),-1).any(1)
        valid=np.isfinite(x)&np.isfinite(y)
        e=abs(np.where(valid,x,0.).astype(float)-np.where(valid,y,0.).astype(float))
        err=e.reshape(len(times),-1).max(1)
        ix=np.flatnonzero(inf|(err>1.e-9))
        return dict(rows=len(times),identical=np.array_equal(x,y),max_finite=float(err.max()),
            domain_changes=int(inf.sum()),first_ms=float(times[ix[0]]) if len(ix) else None)
    fields=["time","feet","contact","normal_upper_N","planned_force"]
    ta,*x=packet(ref/"w55-f","w62-horizons-*.npz",fields)
    tb,*y=packet(path/"w55-f","w62-horizons-*.npz",fields)
    t,i,j=np.intersect1d(np.rint(ta*500),np.rint(tb*500),return_indices=True)
    keep=(t>=start)&(t<b);t=t[keep];i=i[keep];j=j[keep]
    out=dict(common_unbound_from_ms=2*(start-a),until_exclusive_ms=2*(b-a),guard_sha256=sha(ref/"result.json"))
    for field,l,r in zip(fields[1:],x,y):
        if len(t):out[field]=delta(l[i],r[j],(t-a)*2)
    if len(t):out["first_force"]=delta(x[-1][i,0],y[-1][j,0],(t-a)*2)
    with np.load(ref/"signals.npz") as left,np.load(path/"signals.npz") as right:
        for field,s in (("applied_ctrl",1),("raw_fz",10)):
            x=left[field];y=right[field]
            lower=(start-a)*s;upper=min(len(x),len(y),(b-a)*s)
            times=(np.arange(lower,upper)+int(s==10))*2./s
            out[field]=delta(x[lower:upper],y[lower:upper],times)
    return out

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    result=pilot.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    result.update(inspect_port(w,w.out,doc["window"][0],ctrl,hard))
    if doc["arm"]==BASELINE:
        result.update(group="P2B",logical_id=spec["baseline_ids"][doc["duration"]])
    if doc["arm"]==GO:
        changes=[at for at,prior,hyp in w.ctl.go_edits if prior is None or prior!=hyp]
        result.update(group="P2GO",logical_id=spec["go_ids"][doc["duration"]],
            go_replans=len(w.ctl.go_edits),go_vs_guard=compare_go(w.out,doc,spec),
            first_changed_forecast_tick=min(changes) if changes else None)
        np.savez_compressed(w.out/"go-forecast.npz",edits=np.array(w.ctl.go_edits,float).reshape(-1,3),
            fields="tick live_due_s hypothetical_due_s")
    return result

def common_prefix(left,right,cut):
    """Strictly before the first visible signal or legal hypothetical edit.
    Preserve paired early stops and mark incomplete prefixes separately.
    """
    require(cut>=0,"prefix cutoff")
    x=p.read(left/"result.json");y=p.read(right/"result.json")
    require(x["parent_sha256"]==y["parent_sha256"]==sha(left.parent/"parent.json") and
            x["window"][0]==y["window"][0],"same parent")
    origin=x["window"][0]
    fields={}
    def equal(name,u,v):
        fields[name]=bool(np.array_equal(u,v))
    with np.load(left/"signals.npz") as u,np.load(right/"signals.npz") as v:
        for name in ("trace","external","measured","schedule","omega","omega_world","rpy",
                     "applied_ctrl","raw_fz","material_soft"):
            n=cut*(10 if name in ("raw_fz","material_soft") else 1)
            equal(name,u[name][:n],v[name][:n])
        for name in ("gate",):
            a=u[name];b=v[name]
            equal(name,a[np.rint(a[:,0]*500)<origin+cut] if len(a) else a,
                       b[np.rint(b[:,0]*500)<origin+cut] if len(b) else b)
    with np.load(left/"trajectory.npz") as u,np.load(right/"trajectory.npz") as v:
        a=u["control"];b=v["control"]
        equal("plant",a[:cut,:-1] if len(a) else a,b[:cut,:-1] if len(b) else b)
    for glob,keys in (
        ("control-*.npz",("time","mapped_u","force","qacc","planned_contact")),
        ("w62-horizons-*.npz",("time","feet","contact","normal_upper_N","planned_force","reference","state"))):
        a=packet(left/"w55-f",glob,keys);b=packet(right/"w55-f",glob,keys)
        i=np.rint(a[0]*500)<origin+cut;j=np.rint(b[0]*500)<origin+cut
        for name,l,r in zip(keys,a,b):equal(glob+"."+name,l[i],r[j])
    covered=min(x["steps"],y["steps"])>=cut*10
    if not covered:
        fields["same_censor"]=x["steps"]==y["steps"] and x["stop"]==y["stop"]
    return dict(cut=cut,covered=covered,observed=min(x["steps"],y["steps"],cut*10),
        equal=fields,matched=all(fields.values()),passed=bool(cut>0 and covered and all(fields.values())))

def verify(status,path,arm,card,row):
    if arm==GO:
        # There is no unperturbed long GO card. Its short counterpart is
        # identical until the first release, earlier than either impulse.
        reason=None
        status["p4_issued"]=sum(k.endswith("-"+pilot.NOTICE) for k in status["rows"])
        status["p2_issued"]=len(status["rows"])-status["p4_issued"]
        if row.get("hold_violation") or row.get("unbound_lift_ticks"):return "permission_mismatch"
        if row.get("completed") and not row.get("inherited_fulfilled"):return "commitment_mismatch"
        a,b=row["window"]
        cut=(row["first_changed_forecast_tick"] or b)-a
        location=path/(card+"-"+GO)
        common=common_prefix(path/(card+"-guard"),location,cut)
        status["checks"][card+"-go_before_forecast_vs_guard"]=common
        if not common["matched"]:return "causal_prefix_mismatch"
        if card==pilot.PUSH:
            common=common_prefix(path/(pilot.SHORT+"-"+GO),location,250)
            status["checks"]["go_short_vs_impulse"]=common
            if not common["matched"]:return "causal_prefix_mismatch"
    else:reason=pilot.verify(status,path,arm,card,row)
    status["p2b_issued"]=sum(k.endswith("-"+BASELINE) for k in status["rows"])
    status["p2go_issued"]=sum(k.endswith("-"+GO) for k in status["rows"])
    status["p2_issued"]-=status["p2b_issued"]+status["p2go_issued"]
    if row.get("completed") and not row.get("port_verified"):return "precision_verification_failure"
    return reason

def isolate(status,path,row):
    # Only the exact same, verified pre-application port rejection may
    # close one arm without abandoning its independent COW siblings.
    if not isolated_port(status,path,row):return False
    refused=p.read(path/"precision-rejected.json")
    raw=np.asarray(refused["raw"])
    if not np.array_equal(raw,refused["mapped"]):return False
    try:encode(raw,np.zeros(12),np.asarray(refused["bounds"]))
    except ValueError as error:
        if str(error)!="port error exceeds 16 neighboring FP64 values":return False
    else:return False
    reason=verify(status,path.parent,row["arm"],row["duration"],row)
    if reason:
        status["rejection_verification_error"]=reason
        return False
    return True

def design(i):
    require(1<=i<=14,"P2R excludes pilots")
    legacy_guard(PILOT_TREE)
    spec=pilot.design(i)
    spec.update(protocol="P04-dev-P2R",group="P2R",require_moving_prior=True,
        speed_qualification="first qualifying 100-sample window, directed min >=.05, mean >=.10",
        max_ulps=16,stage="screen")
    inputs=[];pins={}
    for j in dispatch.PILOTS:
        f=PILOT_TREE/f"work/p04/P2/parent-{j:02d}/result.json"
        old=p.read(f)
        require(old["id"]==dispatch.key(j),"pilot identity")
        inputs.append(old);pins[j]=sha(f)
    for j in range(8):
        d=p.read(pilot.P1/f"parent-{j:02d}/result.json")
        require(d["status"]=="complete" and len(d["checks"])==4 and
            all(v["passed"] for v in d["checks"].values()),"P1 engineering evidence")
    decision=revised_decision(inputs)
    stopped=decision["stopped_arms"]
    spec.update(pilot_records=pins,gate=decision,stopped_arms=stopped,p2b_planned=4,planned=27,
        primary="H versus G. Reset-only baseline and P4 are separately identified. C slots remain unissued.",
        baseline_ids={card:f"P04-dev-P2B-{i:02d}-{card}" for card in spec["cards"]})
    spec["batches"]=[(arm,cards) for arm,cards in spec["batches"] if arm not in stopped]
    if i in (1,14):
        cards=[pilot.SHORT,pilot.PUSH]
        spec.update(planned=29,p2go_planned=2,go_ids={k:f"P04-dev-P2GO-{i:02d}-{k}" for k in cards})
        spec["batches"].insert(3,(GO,cards))
    spec["batches"].append((BASELINE,list(spec["cards"])))
    require(not any(arm==pilot.C for arm,cards in spec["batches"]),"retired C")
    spec["registration_arms"]=spec["arms"]
    spec["arms"]=list(dict.fromkeys(arm for arm,cards in spec["batches"]))
    return spec

if __name__=="__main__":
    p.run(design(int(sys.argv[1])),control=Revised,configure=configure,select=select,verify=verify,isolate=isolate)

