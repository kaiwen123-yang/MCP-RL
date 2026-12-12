"""P2R launch boundary. Observe P2-00/15, dispatch only 01..14 on this revision.
Keep old reservations paused; never reassign or replace an issued P2 identity.
"""
from p04 import native_continue as base

REVIEW_R="P04-dev-P2R-review"
OLD_QUEUE=base.ROOT.parent/"MCP-RL-p04-ee9bbbbf1dd9/work/p04/native-continuation"
RETIRED=base.ROOT.parent/"MCP-RL-p04-8f3b9cf3534d"
PILOT_TREE=base.ROOT.parent/("MCP-RL-p04-"+base.P2_SHA[:12])
BASELINE="reset_transfer_only"

def revised_decision(pilots):
    """C is deliberately retired. Its runtime and gap never gate other arms."""
    effects={a:[] for a in (base.H,base.S,base.N)}
    for d in pilots:
        only_c_stop=bool(d.get("active") and d["active"].endswith("-"+base.C) and
                         d["status"]=="reconcile")
        base.check(d["status"]=="complete" or only_c_stop,"non-C pilot interruption")
        for name,r in d["rows"].items():
            if name.endswith("-"+base.C):continue
            base.check(not r.get("hold_violation") and not r.get("unbound_lift_ticks"),
                       "pilot permission failure")
            if r.get("completed"):
                base.check(r["inherited_fulfilled"] and r["hard"] and not r["hard"]["bad_ticks"]
                    and r["input_margin_rad"]>=0.,"pilot commitment or hard constraints")
                if r["duration"] in ("hidden_hold_impulse","same_impulse_never_release"):
                    base.check(r["pulse_samples"]==400 and abs(abs(r["lateral_impulse_Ns"])-1.44)<1e-8,
                               "pilot pulse mismatch")
        for name,pair in d["checks"].items():
            if base.C in name:continue
            for z in pair["metrics"].values():
                base.check(not z["covered"] or z["identical"],"pilot prefix mismatch")
        for arm in effects:
            for name,v in d.get("effects",{}).items():
                if not name.endswith("-"+arm):continue
                u=v["metrics"]["applied_ctrl"];fz=v["metrics"]["raw_fz"]
                if u["covered"] and fz["covered"]:
                    effects[arm].append(dict(parent=d["spec"]["parent"],card=name,
                        peak_ctrl_rad=u["max_abs"],peak_fz_N=fz["max_abs"]))
    enabled={k:any(x["peak_ctrl_rad"]>1e-8 and x["peak_fz_N"]>1e-8 for x in v) for k,v in effects.items()}
    base.check(enabled[base.H],"no effective H versus G")
    stopped=[base.C]+[a for a in (base.S,base.N) if not enabled[a]]
    return dict(effects=effects,stopped_arms=stopped,kept_p2_per_parent=12+4*int(enabled[base.S]),
                kept_p4_per_parent=3*int(enabled[base.N]),kept_p2b_per_parent=4,
                reason="C retired after 00 short timing and mixture gap. No C assignment on revised parents.")

def legacy_guard(target):
    base.check(target==PILOT_TREE,"unexpected pilot root")
    base.check((OLD_QUEUE/"HOLD").is_file(),"superseded queue must stay held")
    base.check((RETIRED/"work/p04/native-continuation-r/HOLD").is_file(),"prior P2R must remain held")
    base.check(base.ROOT!=RETIRED,"P2R source was retired")
    current=base.stamp(base.ROOT)
    for i in range(1,15):
        k=base.key(i)
        base.check(not (base.JOBS/(k+".json")).exists() and
            not (target/"work/p04"/(k+".issued")).exists() and
            not (target/"work/p04/P2"/f"parent-{i:02d}").exists(),"P2 identity occupied "+k)
        k=f"P04-dev-P2R-{i:02d}"
        base.check(not (RETIRED/"work/p04"/(k+".issued")).exists() and
            not (RETIRED/"work/p04/P2R"/f"parent-{i:02d}").exists(),"retired P2R identity occupied "+k)
        f=base.JOBS/(k+".json")
        if f.is_file():
            t=base.read(f)
            base.check(t["job"]==k and t["runtime"]==str(base.ROOT) and
                t["command"][1:]==["-B","-u","-m","p04.native_p2r",str(i)] and
                (base.OUT/(k+".issued")).read_text().strip()==current,
                "foreign P2R lease "+k)

def revised_plan(target,rev):
    graph={}
    for k,task in base.plan(target,rev).items():
        if task["external"]:
            graph[k]=task
        elif k==base.REVIEW:
            graph[REVIEW_R]=dict(task,args=["P2R",str(base.OUT/"P2R"),REVIEW_R,str(target/"work/p04/P2")],
                                 dest=REVIEW_R)
        else:
            i=int(task["args"][0])
            base.check(1<=i<=14,"P2R scope")
            graph[f"P04-dev-P2R-{i:02d}"]=dict(task,module="p04.native_p2r",root=str(base.ROOT),
                dest=f"P2R/parent-{i:02d}",revision=rev)
    front=[base.key(0),base.key(15),"P04-dev-P2R-01","P04-dev-P2R-14"]
    return {k:graph[k] for k in front+[j for j in graph if j not in front]}

if __name__=="__main__":
    base.main(revised=True)

