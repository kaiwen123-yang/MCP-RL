"""Independent native-event audit for IROS-R1 closed branches. No dynamics.
Snapshot admission is frozen before reads. The terminal mode follows the original
queue closure. Exploratory labels here do not replace any registered endpoint.
"""
from pathlib import Path
import json
import os
import sys
import time
import itertools
import numpy as np
from p03.f_clock import sha,require,continuous
from p03.paired_action_review import load,store
from p03.iros_native import ARMS, MOVES, LEGS, AUDIT_HASH

SCHEDULE=Path("/root/autodl-tmp/MCP-RL-p03-8241ebccf343/work/p03/IROS-queue/status.json")
ROOT=Path(__file__).resolve().parents[2]


def inspect(path,parent,source):
    x=load(path/"result.json")
    require(sha(path.parent/"parent.json")==x["parent_sha256"] and
            sha(path/"signals.npz")==x["clock_sha256"],"parent or signal drift")
    with np.load(path/"signals.npz") as z:
        trace=z["trace"];fz=z["raw_fz"];gate=z["gate"]
    if len(trace)==0:
        return dict(available=False,reason="empty_trace",stop=x["stop"])
    o=parent["stamp"]["ticks"]
    a,b=x["window"]
    require(np.array_equal(trace[:,0],o+np.arange(len(trace))) and
            np.array_equal(trace[:,1].astype(bool),(trace[:,0]>=a)&(trace[:,0]<b)) and
            len(fz)==x["steps"],"timeline drift")
    req=x.get("hard") or {}
    out=dict(available=True,arm=x["arm"],move=x["move"],steps=x["steps"],stop=x["stop"],
        clocks_match=True,same_prefix=source.get("same_prefix",False),registered_success=source.get("success",False),
        numerical_check=req.get("bad_ticks"),source_sha256=sha(path/"result.json"),
        direction=parent["spec"]["route"],legacy_lift=x.get("lift_by_old_1650ms"),
        matched_steps=min(len(gate),len(trace)),extra_unmatched=len(trace)-len(gate))
    i0=a-o;i1=b-o
    if len(trace)<=i1:
        return dict(out,coverage="recovery_not_observed")
    pause=trace[i0:i1]
    reach=trace[i1:]
    yaw=np.unwrap(trace[:,8])
    out.update(coverage="post_release",release_yaw_deg=np.degrees(trace[i1,8]),
        yaw_during_pause_deg=np.degrees(yaw[i1]-yaw[i0]),
        yaw_after_release_deg=np.degrees(yaw[-1]-yaw[i1]),
        maximum_brake_displacement_m=np.max(np.linalg.norm(pause[:,3:5]-pause[0,3:5],axis=1)),
        terminal_pause_100ms_speed_p95_mps=np.percentile(np.linalg.norm(pause[-50:,6:8],axis=1),95),
        terminal_pause_100ms_yaw_change_deg=np.degrees(yaw[i1]-yaw[i1-50]),
        pause_end_reference_speed=np.linalg.norm(pause[-1,9:11]),
        terminal_pause_100ms_xy_change_m=np.linalg.norm(trace[i1,3:5]-trace[i1-50,3:5]))
    # Recovery requires a fresh post-window choice. Reconstruct both relevant
    # leg IDs and normal forces, excluding a subsequent swing of that leg.
    contacts=[json.loads(line) for line in (path/"w55-f/contact-events.jsonl").read_bytes().splitlines() if line]
    events=[e for e in contacts if e["kind"]=="liftoff_committed" and round(e["time_s"]*500)>=b]
    commands=[q for q in x["commits"] if round(q["t"]*500)>=b]
    touches={e["target_event_id"]:e for e in contacts if e["kind"]=="actual_touchdown"}
    pairs=[]
    for k,e in enumerate(events[:2]):
        legs=[LEGS.index(leg) for leg in e["legs"]]
        first=round(e["time_s"]*500)
        lower=round(e["time_s"]*5000)-10*o
        cmd=commands[k] if k<len(commands) else None
        legal=bool(cmd and cmd["option"]==0 and set(cmd["pair"])==set(legs) and
                   first-round(cmd["t"]*500)>=35 and e["handover"]["ready"])
        released=[]
        touch=[]
        for j,tag in zip(legs,e["target_event_ids"],strict=True):
            arrival=touches.get(tag)
            if arrival is None:
                touch.append(None);released.append(None)
                continue
            require(arrival["legs"]==[LEGS[j]],"touchdown id mismatch")
            end=round(arrival["time_s"]*5000)-10*o
            hit=continuous(fz[lower:end-1,j]<1.,21)
            released.append(None if hit is None else (lower+hit+1-i1*10)/5)
            touch.append(end)
        bearing=None
        if None not in touch:
            upper=round(events[k+2]["time_s"]*5000)-10*o-1 if k+2<len(events) else len(fz)
            start=max(touch)
            idx=continuous((fz[start-1:upper][:,legs]>=.1*parent["mass"]*9.81).all(1),201)
            bearing=None if idx is None else (start+idx-i1*10)/5
        pairs.append(dict(legs=legs,ids=e["target_event_ids"],request_ok=legal,
            command_ms=None if cmd is None else (round(cmd["t"]*500)-b)*2,lift_ms=(first-b)*2,
            unloaded_confirm_ms=released,touchdown_confirm_ms=[None if q is None else (q-i1*10)/5 for q in touch],
            load40_ms=bearing))
    if parent["spec"]["route"]=="forward":
        speed=reach[:,6]
        progress=reach[:,3]-reach[0,3]
    else:
        delta=np.asarray(parent["home"])[:2]-reach[:,3:5]
        r=np.linalg.norm(delta,axis=1)
        speed=(delta*reach[:,6:8]).sum(1)/np.maximum(1.e-9,r)
        progress=r[0]-r
    out.update(post_lifts=len(events),first_two=pairs,verified_command_and_load=bool(len(pairs)==2 and
          set(pairs[0]["legs"]).isdisjoint(pairs[1]["legs"]) and
          all(v["request_ok"] and v["load40_ms"] is not None and None not in v["unloaded_confirm_ms"] for v in pairs)),
          terminal_200ms_mean_signed_speed_mps=float(speed[-100:].mean()),
          max_observed_progress_m=float(progress.max()))
    if pairs:
        j=pairs[0]["lift_ms"]//2
        out.update(prelift_progress_m=progress[j],prelift_yaw_delta_deg=np.degrees(yaw[i1+j]-yaw[i1]),
                   prelift_position_lead_m=np.linalg.norm(reach[j,12:14]-reach[j,3:5]))
    speed_ok=np.zeros(len(reach),bool)
    if out["verified_command_and_load"]:
        speed_ok=(speed>=.10)&(2*np.arange(len(reach))>=pairs[1]["load40_ms"])
    onset=continuous(speed_ok,51)
    out["speed_after_two_loads_ms"]=None if onset is None else 2*onset
    out["additional_diagnostic_success"]=bool(out["registered_success"] and onset is not None)
    return out


def scan(schedule):
    admitted=[]
    for i in range(24):
        owner=schedule["rows"][str(i)]
        if not owner.get("folder"):
            continue
        p=Path(owner["folder"])
        if not (p/"status.json").exists() or not (p/"parent.json").exists():
            continue
        status=load(p/"status.json");parent=load(p/"parent.json")
        require(status["audit_sha256"]==AUDIT_HASH and parent["spec"]["parent"]==i,"binding drift")
        for name,row in status["rows"].items():
            admitted.append((i,p/name,parent,row))
    return admitted


def run(output):
    records=scan(load(SCHEDULE))
    output.mkdir(parents=True,exist_ok=False)
    reads=[]
    for i,p,parent,src in records:
        try:
            result=inspect(p,parent,src)
        except Exception as exc:
            result=dict(available=False,error=repr(exc))
        reads.append(dict(parent=i,key=p.name,**result))
    store(output/"events.json",reads)
    tables=[]
    for route,arm in itertools.product(("return","forward","reverse"),ARMS):
        g=[r for r in reads if r.get("direction")==route and r.get("arm")==arm]
        if not g:
            continue
        tables.append(dict(direction=route,arm=arm,n=len(g),
            registered=sum(bool(r.get("registered_success")) for r in g),
            verified_new_command_unloading_and_load=sum(bool(r.get("verified_command_and_load")) for r in g),
            additional_diagnostic_success=sum(bool(r.get("additional_diagnostic_success")) for r in g)))
    summary=dict(reviewed=len(reads),planned_slots=648,unavailable=sum(not x.get("available") for x in reads),
        events_sha256=sha(output/"events.json"),tables=tables,new_physics_steps=0,
        scope="Independent thresholds. Fz below 1N for 4ms is an unloading proxy, not proof of geometrical clearance. "
              "Require both fresh post-pause command identities, landing identities and 40ms pair loads. "
              "Supplementary signed speed >=0.10m/s continuously for 100ms after both loads. No primary score edited.")
    store(output/"summary.json",summary)
    print(json.dumps(summary,allow_nan=False))


if __name__=="__main__":
    if sys.argv[1:]==["--wait"]:
        while "finished" not in load(SCHEDULE):
            time.sleep(30)
    else:
        require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61")
        require(sys.argv[1] in ("preview","final"),"registered output")
        run(ROOT/"work/p03"/("P03-dev-IROS-events-"+sys.argv[1]))
