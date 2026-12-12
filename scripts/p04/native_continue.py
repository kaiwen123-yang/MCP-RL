"""Read-only pilot reconciliation plus bounded P2/P4 dispatch on D57.
Run under tmux: python -B -u -m p04.native_continue /absolute/frozen/p2-root
An existing ticket is never relaunched, including after a scheduler restart.
"""
from pathlib import Path
import fcntl,hashlib,json,os,subprocess as sp,sys,time
from p02x.resident import put,read,ROOT,FLAGS,POOL

P2_SHA="4e3d65c4816557ffe9df441c21a4ab147d1cb6c3"
JOBS=POOL/"jobs"
OUT=ROOT/"work/p04"
PLACE=OUT/"native-continuation"
REVIEW="P04-dev-P2-review"
PILOTS=(0,15)
END=("done","blocked","reconcile")
LIVE=("waiting","running","submitted")
H="hold_horizon"
C="shared_control_two_outcomes"
S="stand_restart"
N="notice50"
LIMIT=13

def check(ok,reason):
    if not ok:raise ValueError(reason)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def key(i):return f"P04-dev-P2-{i:02d}"
def stamp(root):
    rev=sp.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    check(root.resolve()==root and root.name=="MCP-RL-p04-"+rev[:12],"not a frozen tree")
    return rev

def plan(target,rev):
    tasks={}
    # Counterbalanced queue order. Keep all 16 parent IDs and original upper limits.
    for i in (0,15,7,8,3,12,4,11,6,9,1,14,5,10,2,13):
        tasks[key(i)]=dict(root=str(target),revision=P2_SHA,module="p04.native_p2",
            args=[str(i)],external=i in PILOTS,ram=5,scratch=10,dest=f"P2/parent-{i:02d}")
    tasks[REVIEW]=dict(root=str(ROOT),revision=rev,module="p04.native_review",external=False,
        args=["P2",str(target/"work/p04/P2"),REVIEW],dest=REVIEW,ram=4,scratch=1)
    return tasks

def occupancy():
    extra=0
    ready=True
    for group in (1,3,"3U","3F"):
        for i in range(8):
            f=JOBS/f"P04-dev-P{group}-{i:02d}.json"
            if not f.is_file():
                if group==1:raise ValueError("P1 predecessor missing")
                continue
            t=read(f)
            if t["state"]!="ended":
                check(t["state"] in LIVE and Path("/proc",str(t["owner_pid"])).is_dir(),"unowned original ticket")
                extra+=1
                if group==1:ready=False
            elif group==1:
                check(t["exit_code"]==0,"P1 lease failed")
                r=read(Path(t["runtime"])/f"work/p04/P1/parent-{i:02d}/result.json")
                check(r["status"]=="complete" and len(r["checks"])==4 and
                      all(v["passed"] for v in r["checks"].values()),"P1 prefix not proven")
    return extra,ready

def observe(k,task,r,process):
    path=Path(task["root"])/"work/p04"
    f=JOBS/(k+".json")
    issued=path/(k+".issued")
    if not f.exists():
        if task["external"]:raise ValueError("pilot lease not registered")
        if r["state"]=="submitted" and process is not None and process.poll() is None:return
        check(r["state"]=="pending" and not issued.exists(),"uncertain dispatch; no retry")
        return
    d=read(f)
    check(d["job"]==k and d["runtime"]==task["root"] and
          d["command"][1:]==["-B","-u","-m",task["module"],*task["args"]],"ticket mismatch")
    check(issued.read_text().strip()==task["revision"],"issued source mismatch")
    dest=path/task["dest"]
    r.update(state=d["state"],pid=d.get("pid"),output=str(dest),ticket=str(f))
    if d["state"]!="ended":
        check(d["state"] in LIVE and Path("/proc",str(d["owner_pid"])).is_dir(),"lease owner missing")
        if (dest/"status.json").exists():
            doc=read(dest/"status.json")
            r.update(active=doc.get("active"),closed=len(doc["rows"]),status=doc["status"])
        return
    check(d.get("exit_code")==0,"nonzero lease exit")
    review=task["module"]=="p04.native_review"
    rec=dest/("summary.json" if review else "result.json")
    doc=read(rec)
    if review:
        revised=task["args"][0]=="P2R"
        check(doc["planned"]==(428 if revised else 368) and doc["by_group"]["P2"]["planned"]==320 and
              doc["by_group"]["P4"]["planned"]==48,"review denominator")
        if revised:check(doc["by_group"]["P2B"]["planned"]==56 and
                         doc["by_group"]["P2GO"]["planned"]==4,"additional denominator")
        r.update(groups=doc["by_group"],issues=doc["issues"])
        check(not doc["issues"],"audit inconsistencies")
    else:
        expected=27+2*int(int(task["args"][0]) in (1,14)) if task["module"]=="p04.native_p2r" else 23
        check(doc["id"]==k and doc["planned"]==expected,"parent identity")
        r.update(status=doc["status"],closed=len(doc["rows"]),active=None,unissued=doc["unissued"],
                 p2_closed=sum(a["arm"] not in (N,"reset_transfer_only","go_only") for a in doc["rows"].values()),
                 p2go_closed=sum(a["arm"]=="go_only" for a in doc["rows"].values()),
                 p2b_closed=sum(a["arm"]=="reset_transfer_only" for a in doc["rows"].values()),
                 p4_closed=sum(a["arm"]==N for a in doc["rows"].values()))
    r.update(state="done",receipt=str(rec),sha256=sha(rec),lease_sha=sha(f))

def evidence(d):
    check(d["status"]=="complete" and len(d["rows"])==23 and
        d["p2_issued"]==20 and d["p4_issued"]==3,"pilot incomplete")
    check(len(d["checks"])==20,"pilot prefix count")
    for pair in d["checks"].values():
        for z in pair["metrics"].values():
            check(z["covered"] and z["identical"],"pilot prefix failure")
    pulses=0;coupled=0
    for z in d["rows"].values():
        check(not z.get("unbound_lift_ticks") and not z.get("hold_violation"),"unbound action")
        if z["completed"]:
            check(z["inherited_fulfilled"] and z["hard"] and z["hard"]["bad_ticks"]==0 and
                z["input_margin_rad"]>=0.,"commit or hard constraints")
        if z.get("coupled_solves"):
            check(z["worst_row_fraction"]<=1.,"coupled QP primal residual")
            coupled+=z["distinct_plans"]
        if z["duration"] in ("hidden_hold_impulse","same_impulse_never_release"):
            if z.get("pulse_samples")==400 and abs(abs(z["lateral_impulse_Ns"])-1.44)<1e-8:pulses+=1
    check(pulses==11,"unverified physical impulse")
    result={}
    for candidate in (H,C,S,N):
        values=[v["metrics"] for k,v in d["effects"].items() if k.endswith("-"+candidate)]
        check(len(values)==(3 if candidate==N else 4),"candidate comparisons missing")
        result[candidate]=dict(peak_ctrl_rad=max((v["applied_ctrl"]["max_abs"] for v in values
            if v["applied_ctrl"]["covered"]),default=0.),
            force_and_control=any(v["applied_ctrl"]["covered"] and v["raw_fz"]["covered"] and
                v["applied_ctrl"]["max_abs"]>1e-8 and v["raw_fz"]["max_abs"]>1.e-8 for v in values))
    return dict(effects=result,distinct_coupled_horizons=coupled,pulses=pulses)

def decision(pilots):
    data=[evidence(x) for x in pilots]
    stopped=[]
    for arm in (H,C,S,N):
        visible=any(x["effects"][arm]["peak_ctrl_rad"]>1e-8 for x in data)
        response=any(x["effects"][arm]["force_and_control"] for x in data)
        if not visible:
            check(arm!=H,"H and G executed equivalently")
            stopped.append(arm)
        else:
            check(response,"no paired actuator and force evidence for "+arm)
    if C not in stopped:check(any(x["distinct_coupled_horizons"] for x in data),"identical C forecasts")
    return dict(pilots=data,stopped_arms=stopped,kept_p2_per_parent=20-4*sum(a!=N for a in stopped),
                kept_p4_per_parent=0 if N in stopped else 3)

def start(k,task,row,doc,status):
    root=Path(task["root"])
    check(not (JOBS/(k+".json")).exists() and not (root/"work/p04"/(k+".issued")).exists() and
          not (root/"work/p04"/task["dest"]).exists(),"identity occupied")
    check(stamp(root)==task["revision"],"launch source drift")
    argv=["bash","scripts/p04/launch.sh",k,"1",str(task["ram"]),"0",str(task["scratch"]),
          task["module"],*task["args"]]
    row.update(state="submitted",at=time.time())
    put(status,doc)
    child=sp.Popen(argv,cwd=root,env=dict(os.environ,CODEX_HOOK="0",P04_SHA=task["revision"]))
    print(k,child.pid,flush=True)
    return child


def main(revised=False):
    check(os.getenv("TMUX") and os.getenv("CODEX_HOOK")=="0","frozen tmux only")
    target=Path(sys.argv[1])
    check(target.is_absolute() and target.parent==ROOT.parent and stamp(target)==P2_SHA,"wrong physics root")
    rev=stamp(ROOT)
    if revised:
        from p04.native_continue_r import revised_plan, legacy_guard, revised_decision, REVIEW_R
        place=OUT/"native-continuation-r";review=REVIEW_R
        graph=revised_plan(target,rev)
    else:
        place=PLACE;review=REVIEW;graph=plan(target,rev)
    place.mkdir(parents=True,exist_ok=True)
    lock=(place/"writer.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=place/"plan.json";status=place/"status.json"
    if not spec.exists():put(spec,graph)
    check(read(spec)==graph,"dispatch plan drift")
    doc=read(status) if status.exists() else dict(source=rev,physics=rev if revised else P2_SHA,pilot_physics=P2_SHA,plan_sha=sha(spec),
        planned=dict(P2=320,P4=48,P2B=56 if revised else 0,P2GO=4 if revised else 0),
        rows={k:dict(state="pending") for k in graph},**FLAGS)
    check(doc["source"]==rev and doc["plan_sha"]==sha(spec),"resume source drift")
    rows=doc["rows"];processes={}
    while True:
        for proc in processes.values():proc.poll()
        for k,task in graph.items():
            r=rows[k]
            if r["state"] in END:continue
            try:observe(k,task,r,processes.get(k))
            except Exception as e:r.update(state="reconcile",error=repr(e))
        try:
            if revised:legacy_guard(target)
            extra,ready=occupancy()
            for k,r in rows.items():
                if k==review:continue
                if r["state"]=="reconcile":raise ValueError("reconcile "+k)
                if revised and graph[k]["external"]:continue
                if r["state"]=="done" and r["status"] not in ("complete","no_decision","no_source"):
                    raise ValueError("protocol closure "+k+" "+r["status"])
            pilots=[rows[key(i)] for i in PILOTS]
            if not revised and any(r["state"]=="done" and r["status"]!="complete" for r in pilots):
                raise ValueError("pilot source unavailable")
            if all(r["state"]=="done" for r in pilots) and "decision" not in doc:
                receipts=[]
                for r in pilots:
                    q=Path(r["receipt"])
                    check(sha(q)==r["sha256"],"pilot changed")
                    receipts.append(read(q))
                doc["decision"]=(revised_decision if revised else decision)(receipts)
        except Exception as e:
            doc.setdefault("closure",repr(e));extra=LIMIT;ready=False
        held=(place/"HOLD").exists()
        busy=sum(r["state"] in LIVE for k,r in rows.items() if k!=review)
        for k,task in graph.items():
            r=rows[k]
            if r["state"]!="pending" or task["external"]:continue
            if k==review:
                if not all(v["state"] in END for j,v in rows.items() if j!=review):continue
            elif "closure" in doc:
                r.update(state="blocked",reason=doc["closure"])
                continue
            elif not ready or "decision" not in doc or extra+busy>=LIMIT:continue
            if held:continue
            try:
                processes[k]=start(k,task,r,doc,status)
                if k!=review:busy+=1
            except Exception as e:
                r.update(state="reconcile",error=repr(e))
                if k!=review:doc.setdefault("closure","dispatch reconciliation "+k)
        doc.update(updated=time.time(),hold=held,other_active=extra,p2_active=busy,
            blocked=[k for k,r in rows.items() if r["state"]=="blocked"],
            issues=[k for k,r in rows.items() if r["state"]=="reconcile"],
            closed=sum(r.get("closed",0) for r in rows.values()),
            done=sum(r["state"]=="done" for r in rows.values()))
        finished=all(r["state"] in END for r in rows.values())
        if finished:doc["finished"]=time.time()
        put(status,doc)
        if finished:break
        time.sleep(12)

if __name__=="__main__":main()

