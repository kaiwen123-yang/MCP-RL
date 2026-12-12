"""P2 16 development parents, four cards, five controllers.
Three P4 notice interventions reuse each live parent. No standalone retries.
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from p04 import native_p1 as p
from p04.native_p3 import Horizon
from p04.native_minimax import solve_pair
from p03.f_clock import tick,continuous,require,sha

C="shared_control_two_outcomes"
H="hold_horizon"
G="guard"
S="stand_restart"
NOTICE="notice50"
SHORT="short_brake"
LONG="hidden_hold"
PUSH="hidden_hold_impulse"
NEVER="same_impulse_never_release"
ARMS=(G,H,C,S,"edge")
P1=p.ROOT.parent/"MCP-RL-p04-e6b0bda33554/work/p04/P1"

class Ready(Exception):
    pass

class Coupled(Horizon):
    branch=None
    standing_anchor=None

    def _event(self,t,kind,legs,**extra):
        if kind=="liftoff_committed" and self.w62_mode in (0,2):
            require(np.array_equal(self.w62_decisions[-1]["action"],self.w62_action),
                    "B0 offsets changed while committed")
            extra.update(consumed_action=self.w62_action.tolist())
        return super()._event(t,kind,legs,**extra)

    def _body_reference(self,t,mq,mission):
        x,ref=super()._body_reference(t,mq,mission)
        # Same live slewed braking and yaw. After the XY reference comes to
        # rest a simple stand/restart comparator anchors the measured COM.
        if self.r2_method==S and self.r2_blocked and np.linalg.norm(mission.v[:2])<1e-8:
            if self.standing_anchor is None:self.standing_anchor=mq["com"][:2].copy()
            ref[1:,3:5]=self.standing_anchor
            ref[1:,9:11]=0.
        return x,ref

    def _forecast_events(self,t,end_time,mq,mission):
        previous=self.forecasting_hold
        prior=self.next_liftoff
        try:
            if self.branch=="go":
                # Hypothetical release observed next tick. 70 ms is B0's
                # legal quick duration. Respect longer mechanical delays.
                self.next_liftoff=max(prior or t,t+.072)
            if self.r2_blocked and self.r2_method in (C,S):
                self.forecasting_hold=self.branch!="go"
            return super()._forecast_events(t,end_time,mq,mission)
        finally:self.forecasting_hold=previous;self.next_liftoff=prior

    def _future_contact_feet(self,t,times,mq,mission):
        contact,feet=super()._future_contact_feet(t,times,mq,mission)
        if self.branch:
            self.scenarios[self.branch]=contact[:-1].copy()
        return contact,feet

    def replan(self,t,data,mq,mission):
        if not (self.r2_blocked and self.r2_method==C and self.w62_mode is None):
            return super().replan(t,data,mq,mission)
        # Both horizon matrices are assembled through CommonForceControl.
        # The first assembly is intercepted before solver and publication.
        require(not self.macro_request[2],"unaccounted W59 gradient")
        self.scenarios={}
        try:
            self.branch="go"
            try:super().replan(t,data,mq,mission)
            except Ready:pass
            else:raise ValueError("go horizon was published independently")
            self.branch="wait"
            return super().replan(t,data,mq,mission)
        finally:self.branch=None

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        if kind!="mpc" or not self.branch:
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        if self.branch=="go":
            self.go=(P,q,A,lo,hi)
            raise Ready()
        go=self.go
        wait=(P,q,A,lo,hi)
        require(np.array_equal(self.scenarios["wait"][0],self.scenarios["go"][0]),"contact at zero")
        n=self.cfg["mpc"]["intervals"]
        nx=12*(n+1)
        def native(*args):
            P,q,A,l,u,initial=args
            return super(Coupled,self)._solve(P,q,A,l,u,"mpc",t,initial)
        def preserve(stem):
            for label,(P,q,A,l,u) in (("wait",wait),("go",go)):
                path=self.record_dir/(stem+"-"+label)
                sparse.save_npz(str(path)+"-P.npz",P)
                sparse.save_npz(str(path)+"-A.npz",A)
                np.savez_compressed(str(path)+".npz",q=q,lower=l,upper=u)
        try:
            x,y,stats,proof=solve_pair(wait,go,n,native,self.cfg["qp"])
        except Exception:
            preserve("failed-p04-coupled")
            raise
        if not self.certificates:
            preserve("p04-first")
            np.savez_compressed(self.record_dir/"p04-first-selected.npz",wait=x,go=y)
        self.certificates.append(dict(tick=tick(t),**proof))
        self.scenario_rows.append((tick(t),self.scenarios["wait"],self.scenarios["go"],
             x[nx:].reshape(n,4,3),y[nx:].reshape(n,4,3)))
        return x,stats

def design(i):
    require(0<=i<16,"unregistered P2 index")
    spec=p.design(i%8)
    # Drawn independently of the initial-condition and specimen RNG.
    duration=int(np.random.default_rng(402991).integers(650,975,16)[i])
    impulse_tick=430+20*((i//2+i//4)%2)
    direction=(-1)**(i//8+i//4%2+i%2)
    spec.update(group="P2",protocol="P04-dev-P2",parent=i,specimen=805100+i,seed=805200+i,
        route=("forward","reverse")[i//8],entry=("precommitted_before_swing","in_swing")[i//2%2],
        medium=("front_only","all_patch")[i//4%2],load_kg=.35 if i%2 else 0.,
        load_side=1,arms=ARMS,cards={SHORT:250,LONG:duration,PUSH:duration,NEVER:duration},
        notice_arm=NOTICE,autonomy="each swing requires B0 commit; inherited commitment must continue",
        p2_planned=20,p4_planned=3,planned=23,impulse_tick=impulse_tick,
        commitment="B0 pair, mode, earliest time and offsets; absolute landing fixed only at actual lift",
        impulse_s=.080,lateral_force_N=18.*direction,
        after_ticks=2000,primary="C vs H. No-release card has no restart score.")
    spec["batches"]=[(arm,[SHORT]) for arm in (G,H,C)]
    spec["batches"]+=[(arm,[LONG,PUSH,NEVER]) for arm in (G,H,C)]
    spec["batches"]+=[(arm,[SHORT,LONG,PUSH,NEVER]) for arm in (S,"edge")]
    spec["batches"]+=[(NOTICE,[SHORT,LONG,PUSH])]
    return spec

def configure(w,spec,card,arm,tr,a,b):
    w.ctl.certificates=[]
    w.ctl.scenario_rows=[]
    w.pulse=[]
    if card in (PUSH,NEVER):
        native=w.joint.before_physics
        start=a+spec["impulse_tick"]
        stop=start+round(spec["impulse_s"]*500)
        def before(dt,phase):
            ok=native(dt,phase)
            if ok and start<=w.ticks<stop:
                previous=w.data.xfrc_applied[w.base,1]
                w.data.xfrc_applied[w.base,1]+=spec["lateral_force_N"]
                delta=w.data.xfrc_applied[w.base,1]-previous
                w.pulse.append([w.data.time,delta,*w.data.xfrc_applied[w.base]])
            return ok
        w.joint.before_physics=before
    return evaluate

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    a,b=doc["window"];n=b-a
    arm=doc["arm"];card=doc["duration"]
    released=card!=NEVER
    t=spec["impulse_tick"]
    result=dict(group="P4" if arm==NOTICE else "P2",release_scheduled=released,
        pulse_samples=len(w.pulse),lateral_impulse_Ns=sum(v[1] for v in w.pulse)*.0002,
        coupled_solves=len(w.ctl.certificates))
    if card in (PUSH,NEVER):
        np.savez_compressed(w.out/"pulse.npz",data=np.asarray(w.pulse).reshape(-1,8))
        if w.pulse:
            time=np.asarray(w.pulse)[:,0]
            require(np.allclose(time-(a+t)*.002,np.arange(len(time))*.0002,rtol=0.,atol=1.e-8),"pulse clock")
            result.update(pulse_start_s=time[0],pulse_end_exclusive_s=time[-1]+.0002)
        if doc["completed"]:
            require(len(w.pulse)==400,"disturbance duration")
            require(abs(result["lateral_impulse_Ns"]-.08*spec["lateral_force_N"])<1.e-9,"pulse integral")
    if arm==C and w.ctl.certificates:
        proof=w.ctl.certificates
        ticks,h,g,x,y=map(np.asarray,zip(*w.ctl.scenario_rows))
        require(np.array_equal(x[:,0],y[:,0]),"nonanticipativity")
        np.savez_compressed(w.out/"coupled.npz",ticks=ticks,hold_contact=h,go_contact=g,hold_force=x,go_force=y)
        p.save(w.out/"certificates.json",dict(
            fields="weight_hold hold_cost go_cost mixture_gap hold_ratio go_ratio iterations status",rows=proof))
        result.update(distinct_plans=int((h!=g).any((1,2)).sum()),
            worst_row_fraction=max(k["original_max_fraction"] for k in proof),
            max_mixture_gap=max(k["mixture_gap"] for k in proof),
            coupled_median_ms=np.median([k["elapsed_s"] for k in proof])*1000)
    if len(tr)>=t:
        result["pre_pulse_still"]=bool(np.all(np.linalg.norm(tr[t-101:t,6:8],axis=1)<=.05) and
            np.all(np.linalg.norm(omega[t-101:t],axis=1)<=.35))
    inherited=spec["entry"]=="precommitted_before_swing"
    parent=p.read(w.out.parent/"parent.json")
    lifts=[e for e in doc["contacts"] if e["kind"]=="liftoff_committed"]
    touches={e["target_event_id"] for e in doc["contacts"] if e["kind"]=="actual_touchdown"}
    if inherited:
        d=p.read(w.out/"b0-decisions.json")[parent["live_commit_id"]-1]
        strokes=[v for v in p.read(w.out/"b0-swings.json") if tick(v["time_s"])>=a]
        result["inherited_commit"]=dict(id=parent["live_commit_id"],decision=d,
            realized=strokes[:2] if lifts else [],absolute_landing_known_at_commit=False)
        ok=bool(lifts and lifts[0]["commit_id"]==parent["live_commit_id"] and
            lifts[0]["consumed_mode"]==d["mode"] and
            sorted(d["pair"])==sorted(e["leg"] for e in strokes[:2]) and
            abs(parent["next_due"]-lifts[0]["nominal_due_s"])<1e-8 and
            all(k in touches for k in lifts[0]["target_event_ids"]))
    else:ok=all(k in touches for k in parent["pending_touch"] if k is not None)
    result["inherited_fulfilled"]=ok
    if released:
        result.update(p.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard))
        result["success"]=bool(result.get("success") and ok and parent["pre200_moving"])
    else:
        unbound=[tick(e["time_s"]) for e in lifts if e["commit_id"] is None]
        violation=bool(doc["commits"] or unbound or any(e["commit_tick"]>=a for e in lifts if e["commit_id"]))
        margin=None
        if len(ctrl):
            lo,hi=w.model.actuator_ctrlrange.T
            margin=float(np.minimum(ctrl-lo,hi-ctrl).min())
        still=bool(len(tr)>=101 and (np.linalg.norm(tr[-101:,6:8],axis=1)<=.05).all() and
                   (np.linalg.norm(omega[-101:],axis=1)<=.35).all())
        result.update(unbound_lift_ticks=unbound,hold_violation=violation,input_margin_rad=margin,
            success=None,restart=None,still200=still,hold_success=bool(doc["completed"] and hard and
            hard["samples"]==len(tr) and not hard["bad_ticks"] and margin>=0. and ok and still and not violation))
    return result


def diff(x,y,n):
    with np.load(x/"signals.npz") as left,np.load(y/"signals.npz") as right:
        result={}
        for key,scale in (("applied_ctrl",1),("raw_fz",10),("trace",1),("schedule",1)):
            a=left[key][:n*scale]
            b=right[key][:n*scale]
            k=min(len(a),len(b))
            err=abs(a[:k]-b[:k]).max(1)
            ids=np.flatnonzero(err>1.e-9)
            result[key]=dict(common=k,covered=k==n*scale,identical=np.array_equal(a,b),
                max_abs=float(err.max(initial=0.)),first_ms=None if not len(ids) else
                (int(ids[0])+(scale==10))*2./scale)
        return result

def verify(status,path,arm,card,row):
    spec=status["spec"]
    n=spec["cards"][card]
    key=card+"-"+arm
    current=path/key
    checks=status["checks"]
    status["p4_issued"]=sum(k.endswith("-"+NOTICE) for k in status["rows"])
    status["p2_issued"]=len(status["rows"])-status["p4_issued"]
    if row.get("hold_violation") or row.get("unbound_lift_ticks"):return "permission_mismatch"
    if row.get("completed") and not row.get("inherited_fulfilled"):return "commitment_mismatch"
    if row.get("hard",{}) and row["hard"]["bad_ticks"]:return "hard_row_failure"
    comparisons=[]
    if card==LONG:comparisons.append((SHORT+"-"+arm,250-(25 if arm==NOTICE else 0)))
    if card==PUSH:comparisons.append((LONG+"-"+arm,spec["impulse_tick"]))
    if card==NEVER:comparisons.append((PUSH+"-"+arm,n))
    if arm==NOTICE:comparisons.append((card+"-edge",n-25))
    for prior,cut in comparisons:
        z=diff(path/prior,current,cut)
        checks[key+" vs "+prior]=dict(cut=cut,metrics=z)
        if any(v["covered"] and not v["identical"] for v in z.values()):return "causal_prefix_mismatch"
    base={H:G,C:H,S:H,NOTICE:"edge"}.get(arm)
    if base:
        z=diff(path/(card+"-"+base),current,n)
        status.setdefault("effects",{})[key]=dict(base=base,cut=n,metrics=z)
    return None

def bind(spec):
    # A small registered interface probe may proceed after both direction
    # pilots. Expansion requires actual pre-release effects in the pilots.
    idx=spec["parent"]
    sources={}
    for i in range(8):
        folder=P1/f"parent-{i:02d}"
        d=p.read(folder/"status.json")
        parent=p.read(folder/"parent.json")
        require(list(map(int,parent["material_mask"]))==p.MASKS[d["spec"]["medium"]]
                and parent["entry"]==d["spec"]["entry"],"P1 entry mismatch")
        require(not any(v["mismatch"] for v in d["checks"].values()),"P1 invalid prefix")
        require(d["status"] in ("issued","complete"),"P1 engineering issue")
        if i in (0,6):
            require(len(d["checks"])==4 and all(v["passed"] for v in d["checks"].values()),"P1 directional gate")
        sources[i]=dict(parent_sha=sha(folder/"parent.json"),observed_pairs=len(d["checks"]))
    spec.update(p1_sources=sources,stage="interface" if idx in (0,15) else "screen")
    if idx in (0,15):return
    keep=set(ARMS+(NOTICE,))
    records={}
    for i in (0,15):
        q=p.OUT/"P2"/f"parent-{i:02d}"/"result.json"
        d=p.read(q)
        require(d["status"]=="complete","pilot not closed cleanly")
        records[i]=dict(sha=sha(q),effects={})
        for candidate in (H,C,S,NOTICE):
            values=[v["metrics"]["applied_ctrl"] for k,v in d["effects"].items() if k.endswith("-"+candidate)]
            records[i]["effects"][candidate]=max((v["max_abs"] for v in values if v["covered"]),default=None)
    for candidate in (H,C,S,NOTICE):
        effects=[r["effects"][candidate] for r in records.values()]
        if not any((x or 0.)>1e-8 for x in effects):
            if candidate==H:raise ValueError("no effective H vs G; stop expansion")
            keep.discard(candidate)
    spec.update(pilot_records=records,stopped_arms=sorted(set(ARMS+(NOTICE,))-keep))
    spec["batches"]=[(a,cards) for a,cards in spec["batches"] if a in keep]

if __name__=="__main__":
    spec=design(int(sys.argv[1]))
    bind(spec)
    p.run(spec,control=Coupled,configure=configure,verify=verify)

