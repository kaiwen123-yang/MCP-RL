"""IROS-R1 supervisor. Never reissues a pilot or a submitted W61 identity."""
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
import numpy as np
from p03.f_clock import sha, require, save
from p03.paired_action_review import load

ROOT=Path(__file__).resolve().parents[2]
POOL=Path("/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs")
STATE=ROOT/"work/p03/IROS-queue"
PIN="64268c6e05aca7088560424b1aac3eb256984167d31fd3046b3b7c7491dca8c2"
N=24
TERMINAL=("done","reconcile","blocked")
ARMS=("original","clock","reference","both","yaw","cautious","load","forecast","lag40")


def predecessor(i):
    # Route-specific pilot coverage. Reverse is an independent low-yaw stress test.
    if i<4:
        return None
    j=i%6
    if i<12:
        return j if j<4 else j-2
    return j+6


def job(i):
    return f"P03-dev-IROS-R1-{i:02d}" if i<N else "P03-dev-IROS-R1-summary"


def observe(i,item):
    p=POOL/(job(i)+".json")
    if not p.exists():
        return
    ticket=load(p)
    require(ticket["job"]==job(i),"unexpected W61 owner")
    root=Path(ticket["runtime"])
    if i<N:
        require(ticket["command"][-2:]==["p03.iros_native",str(i)] and
                sha(root/"scripts/p03/iros_native.py")==PIN,"native identity conflict")
        folder=root/f"work/p03/IROS-R1/parent-{i:02d}"
    else:
        require(root==ROOT and ticket["command"][-1]=="p03.iros_outcome","analysis identity")
        folder=root/"work/p03/P03-dev-IROS-R1-summary"
    item.update(runtime=str(root),ticket=str(p),state=ticket["state"],pid=ticket.get("pid"),
                folder=str(folder),slots=ticket.get("slots",[]))
    status=folder/"status.json"
    if status.exists():
        doc=load(status)
        item.update(rows=len(doc["rows"]),steps=doc["branch_steps"]+doc.get("common_plant_steps",0),
                    active=doc.get("active"),successes=doc["successes"],native_status=doc["status"])
    if ticket["state"]=="ended":
        rec=folder/("result.json" if i<N else "summary.json")
        item.update(exit_code=ticket["exit_code"],lease_sha256=sha(p))
        if ticket["exit_code"]==0 and rec.exists():
            item.update(state="done",receipt=str(rec),receipt_sha256=sha(rec))
        else:
            item.update(state="reconcile",reason="owner exited without clean closure, never replay")
    elif not Path("/proc",str(ticket["owner_pid"])).exists():
        item.update(state="reconcile",reason="uncertain owner state")


def admissible(i,prior):
    # A scientific negative does not invalidate the protocol. Stop only the
    # dependent lane on missing, unmatched or corrupt prefix evidence.
    target=ARMS[:2] if i<12 else ARMS
    if prior["state"] in ("blocked","reconcile"):
        return "blocked","upstream technical issue"
    if "folder" not in prior:
        return "pending",None
    p=Path(prior["folder"])
    h=p/"status.json"
    if not h.exists():
        return "pending",None
    s=load(h)
    keys=["quick-"+a for a in target]
    if not all(k in s["rows"] for k in keys):
        return ("blocked","no auditable comparison") if prior["state"]=="done" else ("pending",None)
    identity=sha(p/"parent.json")
    prefixes=set()
    stops=0
    warnings=[]
    yaw=[]
    complete=0
    spec=s["spec"]
    stamp=load(p/"parent.json")["stamp"]
    origin=stamp["ticks"]
    a=origin+spec["phase_tick"]
    b=a+spec["pause_ticks"]
    for k in keys:
        x=s["rows"][k]
        if x.get("technical_error") or not x.get("prefix_complete") or x.get("parent_sha256")!=identity:
            return "blocked","upstream incomplete synchronized prefix"
        z=load(p/k/"result.json")
        if z["window"]!=[a,b] or z["move"]!="quick" or z["arm"]!=k[6:]:
            return "blocked","mismatched menu"
        if z.get("stop")=="technical_interruption" or z.get("protocol_violation"):
            return "blocked","protocol or technical mismatch"
        hard=z.get("hard") or {}
        if hard.get("bad_ticks") or z.get("stop")=="numerical_iteration_failure":
            warnings.append(k)
        if hard.get("bad_ticks"):
            return "blocked","native hard constraint violation"
        if z.get("completed"):
            complete+=1
        if sha(p/k/"signals.npz")!=z["clock_sha256"]:
            return "blocked","raw signal digest"
        with np.load(p/k/"signals.npz") as packet:
            t=packet["trace"]
        if not np.array_equal(t[:,0],origin+np.arange(len(t))) or not np.array_equal(
                t[:,1].astype(bool),(t[:,0]>=a)&(t[:,0]<b)) or not np.isfinite(t).all():
            return "blocked","pause schedule mismatch"
        if len(t)>b-origin:
            yaw.append(float(np.degrees(t[b-origin,8])))
        if z["completed"] and (len(t)!=b-origin+2000 or z["steps"]!=10*len(t)
                              or hard.get("samples")!=len(t)):
            return "blocked","incomplete common endpoint"
        prefixes.add(z["pause_prefix"])
        if z.get("stop"):
            stops+=1
        for d in z["decisions"]:
            if d["latest_input_tick"]>=d["tick"]:
                return "blocked","observation clock mismatch"
    if len(prefixes)!=1:
        return "blocked","unequal pre-pause state"
    if not complete or not yaw or len(warnings)*2>=len(keys):
        return "blocked","insufficient completed traces or repeated numerical failure"
    if spec["route"] in ("forward","reverse") and max(map(abs,yaw))>30.:
        return "blocked","low-yaw parent outside 30 degrees"
    return "ready",dict(parent_sha256=identity,source_task=s["id"],checked=keys,
                        paired_prefix=next(iter(prefixes)),native_stops=stops,
                        complete=complete,yaw_end_of_pause_deg=yaw,numerical_warnings=warnings,
                        exit="negative_comparison" if stops or not all(s["rows"][k].get("success") for k in keys)
                             else "expand_comparison")


def serve():
    require(os.getenv("TMUX") and os.getenv("CODEX_HOOK")=="0","D57 tmux required")
    rev=sp.check_output(["git","rev-parse","HEAD"],text=True).strip()
    require(sha(ROOT/"scripts/p03/iros_native.py")==PIN,"driver changed")
    f=STATE/"status.json"
    data=load(f) if f.exists() else dict(source=rev,started=time.time(),deadline=None,
            wall_deadline_enabled=False,kill_on_conversation_end=False,planned_parents=N,
            branches_per_parent=27,total_slots_planned=N*27,rows={
                str(i):dict(job=job(i),state="pending",previous=predecessor(i) if i<N else "all")
                for i in range(N+1)})
    require(data["source"]==rev,"supervisor identity changed")
    rows=data["rows"]
    for i in range(4):
        require((POOL/(job(i)+".json")).exists(),"pilot ticket missing "+str(i))
    env=dict(os.environ,P03_SHA=rev,CODEX_HOOK="0")
    children={}
    while True:
        for i in range(N+1):
            row=rows[str(i)]
            if row["state"] in TERMINAL:
                continue
            p=children.get(i)
            if p is not None and p.poll() is not None:
                row["child_rc"]=p.returncode
            try:
                observe(i,row)
            except Exception as exc:
                row.update(state="reconcile",reason=repr(exc))
            if row["state"]=="submitted" and (p is None or p.poll() is not None):
                row.update(state="reconcile",reason="uncertain launch, preserve issued identity")
        save(f,data)
        busy=sum(r["state"] in ("submitted","waiting","running") for r in rows.values())
        for i in range(4,N+1):
            row=rows[str(i)]
            if row["state"]!="pending" or busy>=16:
                continue
            if i<N:
                try:
                    action,reason=admissible(i,rows[str(predecessor(i))])
                except Exception as exc:
                    action,reason="blocked",repr(exc)
                if action=="blocked":
                    row.update(state="blocked",reason=reason)
                    continue
                if action!="ready":
                    continue
                row["gate"]=reason
                args=["1","4","0","4","p03.iros_native",str(i)]
            else:
                if not all(rows[str(n)]["state"] in TERMINAL for n in range(N)):
                    continue
                args=["1","3","0","1","p03.iros_outcome"]
            command=["bash","scripts/p03/launch.sh",job(i),*args]
            row.update(state="submitted",command=command,submitted=time.time())
            save(f,data)
            try:
                children[i]=sp.Popen(command,env=env,cwd=ROOT)
                row["owner"]=children[i].pid
                print(job(i),row["owner"],flush=True)
                busy+=1
            except Exception as exc:
                row.update(state="reconcile",reason=repr(exc))
        data.update(updated=time.time(),ended=sum(x["state"]=="done" for x in rows.values()),
                    observed_branches=sum(x.get("rows",0) for x in rows.values()))
        save(f,data)
        if all(x["state"] in TERMINAL for x in rows.values()):
            data["finished"]=time.time()
            save(f,data)
            break
        time.sleep(20)


if __name__=="__main__":
    STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        serve()
