"""P3U: new COW identity after a proven command-port floating-point rejection.
Never widen bounds, move bias terms, or repeat an already completed P3 arm.
"""
import sys
import numpy as np
from p04 import native_p1 as p, native_p3 as turn
from p03.f_clock import require,sha,tick

SOURCE=p.ROOT.parent/"MCP-RL-p04-f0e0a60dbb8b/work/p04/P3"
PINS={3:"c348f53052a4dd82b0b9ba0b2bbeeabb0a48d96db6761ac9dac3457854c090dc",
      7:"96bb6c2872af18c08f3e0dd10f106fc41a088f5073dcc9848dd12dc69fb32296"}

def encode(u,bias,box):
    """Exact representable-neighbor count, including a possible exponent change."""
    raw=u+bias
    require(np.isfinite(raw).all(),"nonfinite command")
    bad=np.flatnonzero((raw<box[:,0])|(raw>box[:,1]))
    after=u.copy();edits=[]
    for j in bad:
        require(bias[j]==0.,"biased channel out of range")
        bound=box[j,int(raw[j]>box[j,1])]
        cursor=bound
        for n in range(1,17):
            cursor=np.nextafter(cursor,raw[j])
            if cursor==raw[j]:break
        else:raise ValueError("port error exceeds 16 neighboring FP64 values")
        after[j]=bound
        edits.append(dict(column=int(j),ulps=n,bound=float(bound),prior=float(raw[j]),
                          delta_rad=float(bound-raw[j])))
    final=after+bias
    require(np.all((final>=box[:,0])&(final<=box[:,1])),"encoded input outside box")
    return after,final,edits

def mapped(path):
    rows=[]
    for f in sorted((path/"w55-f").glob("control-*.npz")):
        with np.load(f) as z:rows.append(z["mapped_u"])
    return np.concatenate(rows)

def design(i):
    spec=turn.design(i)
    folder=SOURCE/f"parent-{i:02d}"
    master=folder/"result.json";old=p.read(master)
    if i in PINS:require(sha(master)==PINS[i],"old ticket changed")
    require(old["status"]=="reconcile" and old["id"]==f"P04-dev-P3-{i:02d}","closed failure only")
    require(p.read(folder/"parent.json")["spec"]==old["spec"],"prior parent binding")
    sequence=[(arm,card) for arm in spec["arms"] for card in spec["cards"]]
    require(list(old["rows"])==[card+"-"+arm for arm,card in sequence[:len(old["rows"])]],"P3 order")
    failed=old["active"]
    check=old["rows"][failed]
    require(check["stop"]=="technical_interruption" and
        check["error"].strip().endswith("ValueError: applied bias violates input bounds"),"ineligible failure")
    require(check["hard"]["bad_ticks"]==0 and check["steps"]==10*(check["ticks"]-1),"old WBC record")
    require(check["parent_sha256"]==sha(folder/"parent.json") and
        check["clock_sha256"]==sha(folder/failed/"signals.npz"),"original signals changed")
    require(all(not r.get("stop")=="technical_interruption" for k,r in old["rows"].items() if k!=failed),
            "more than one technical stop")
    rest=sequence[len(old["rows"])-1:]
    require(rest[0][1]+"-"+rest[0][0]==failed and len(rest)==1+old["unissued"],"recovery scope")
    spec.update(group="P3U",protocol="P04-dev-P3U",planned=len(rest),batches=[(x,[y]) for x,y in rest],
        original_root=str(folder),original_result_sha256=sha(master),original_failed=failed,
        reused_without_physics=[k for k in old["rows"] if k!=failed],
        original_planned=6,max_ulps=16)
    return spec

def row_proof(c,t,data,mapped_u,nominal):
    saved_t,A,lo,hi,z,stats=c.precision_problem
    require(t==saved_t and len(lo)==190,"fresh application chart")
    original=A@z
    # The native solver enforces the M1 cap in its own copy of the bound.
    upper=hi.copy()
    upper[156:166:3]=np.minimum(upper[156:166:3],c.w62_upper)
    tol=stats["original_primal_tolerance"]*(10. if stats["status_val"]==2 else 1.)
    q=data.qpos[c.qa];v=data.qvel[c.va]
    before=60*(mapped_u-q)-5*v
    after=60*(nominal-q)-5*v
    delta=after-before
    changed=original.copy()
    # Mean and ten held-torque rows see exactly the same PD increment.
    # Prescribed hip bias is kept external, as in P3.
    changed[6:138]+=np.tile(delta,11)
    def ratio(y):return float(abs(y-np.minimum(np.maximum(y,lo),upper)).max()/tol)
    base,new=ratio(original),ratio(changed)
    require(max(base,new)<=1. and np.max(abs(delta))<=tol,"original-unit WBC recheck failed")
    return dict(verified_rows=190,max_original_ratio=base,max_encoded_ratio=new,tolerance=tol,
        nominal_pd_before=before,nominal_pd_after=after,delta_pd_Nm=delta,
        max_abs_pd_change_Nm=float(max(abs(delta))))

class Precision(turn.Horizon):
    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        z,stats=super()._solve(P,q,A,lo,hi,kind,t,warm)
        if self.r2_method and kind=="wbc":self.precision_problem=(t,A,lo,hi,z,stats)
        return z,stats

    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        if self.r2_method is None:
            return super().update(t,data,mission,contact,grf,soft,material_info,replan)
        # Bypass only Factorial.update's final strict check. Preserve exactly
        # the same replan trigger, controller, solver and external bias.
        u=super(p.Factorial,self).update(t,data,mission,contact,grf,soft,material_info,replan or self.p04_replan)
        bias=self.p04_bias
        index=tick(t)-self.origin
        old=self.old
        if old is not None and index<=self.cut:
            require(np.array_equal(u,old["mapped"][index]),"original mapped command drift")
            require(np.array_equal(self.verified_trace[-1],old["trace"][index]),"original trace drift")
            require(np.array_equal(self.ir_forces[-1],old["measured"][index]),"original force input drift")
            require(np.array_equal(self.schedule[-1],old["schedule"][index]),"original schedule drift")
            require(np.array_equal(data.qvel[3:6],old["omega"][index]),"angular velocity drift")
        box=self.model.actuator_ctrlrange
        raw=u+bias
        try:nominal,final,edits=encode(u,bias,box)
        except ValueError:
            p.save(self.out/"precision-rejected.json",dict(tick=tick(t),mapped=u,bias=bias,raw=raw,bounds=box))
            raise
        if old is not None and index<self.cut:
            require(not edits and np.array_equal(final,old["applied_ctrl"][index]),"original application drift")
        if old is not None and index==self.cut:
            require(edits and self.prefix_samples==10*self.cut,"original rejection did not reproduce")
            self.prefix_verified=True
        if edits:
            proof=row_proof(self,t,data,u,nominal)
            item=dict(tick=tick(t),index=index,edits=edits,mapped=u,encoded=nominal,bias=bias,
                proposed=raw,applied=final,bounds=box,**proof)
            self.changes.append(item)
            p.save(self.out/"precision.json",dict(changes=self.changes))
        return final

def select(w,spec):
    history,counts=turn.select(w,spec)
    if w.stop or not counts["phase"]:return history,counts
    old=p.read(SOURCE/f"parent-{spec['parent']:02d}"/"parent.json")
    require(p.f.native_stamp(w)==old["stamp"],"COW robot, controller, material or time changed")
    return history,counts

def configure(w,spec,card,arm,tr,a,b):
    turn.configure(w,spec,card,arm,tr,a,b)
    ctl=w.ctl
    ctl.origin=a;ctl.changes=[];ctl.old=None;ctl.verified_trace=tr
    ctl.prefix_verified=False;ctl.prefix_samples=0
    name=card+"-"+arm
    if name==spec["original_failed"]:
        source=SOURCE/f"parent-{spec['parent']:02d}"/name
        with np.load(source/"signals.npz") as z:
            old={k:z[k] for k in ("applied_ctrl","trace","measured","schedule","omega","raw_fz","rpy","external","material_soft")}
        old["mapped"]=mapped(source)
        ctl.old=old;ctl.cut=len(old["applied_ctrl"])
        require(len(old["mapped"])==ctl.cut+1,"old rejected WBC action")
        original=w.joint.after_physics
        def after(dt,actual):
            j=ctl.prefix_samples
            if j<len(old["raw_fz"]):
                require(np.array_equal(old["raw_fz"][j],actual[:,2]),"raw force changed")
                require(np.array_equal(old["material_soft"][j],w.joint.soft),"material changed")
                require(np.array_equal(old["applied_ctrl"][j//10],w.data.ctrl),"applied port drift")
                ctl.prefix_samples+=1
            original(dt,actual)
        w.joint.after_physics=after
    return evaluate

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    c=w.ctl
    out=turn.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    out.update(precision_changes=len(c.changes),max_ulp=max(
        (e["ulps"] for item in c.changes for e in item["edits"]),default=0),original_failure=spec["original_failed"])
    if len(ctrl):
        box=w.model.actuator_ctrlrange
        require(np.all((ctrl>=box[:,0])&(ctrl<=box[:,1])),"out-of-range applied input")
        for item in c.changes:
            if item["index"]<len(ctrl):
                require(np.array_equal(ctrl[item["index"]],item["applied"]),"encoded input readback failed")
    if c.old is not None:
        out.update(prefix_verified=False,common_physics_samples=c.prefix_samples)
        with np.load(w.out/"signals.npz") as z:
            checks={}
            for k,value in c.old.items():
                n=c.cut*(10 if k in ("raw_fz","material_soft") else 1)
                new=mapped(w.out) if k=="mapped" else z[k]
                checks[k]=bool(np.array_equal(value[:n],new[:n]))
        out.update(prefix_fields=checks,prefix_verified=bool(c.prefix_verified and all(checks.values())))
    else:out["prefix_verified"]=None
    out["port_verified"]=bool(hard and not hard["bad_ticks"] and
        len(ctrl)==hard["samples"] and all(item["index"]<len(ctrl) for item in c.changes))
    out["success"]=bool(out.get("success") and out["port_verified"] and out["prefix_verified"] is not False)
    return out

def verify(status,path,arm,card,row):
    if row["prefix_verified"] is False:return "prefix_mismatch"
    if not row["port_verified"]:return "precision_verification_failure"
    if row.get("hold_violation") or row.get("unbound_lift_ticks"):return "permission_mismatch"

if __name__=="__main__":
    p.run(design(int(sys.argv[1])),control=Precision,setup=turn.setup,select=select,configure=configure,verify=verify)

