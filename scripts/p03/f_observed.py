"""P03-dev-F04. Re-evaluate W63 with the direct physical F03 clock.

One unique non-WAIT owner per swing. A fixed 2.4 s observation cap is
independent of the subsequent release. A target may not borrow the next cycle.
"""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from p03.f_clock import ROOT,JOBS,require,sha,save,continuous

INDEX = Path("/root/autodl-tmp/MCP-RL-p03-17722c759943/work/p03/F02/events.jsonl")
DIGEST = "2f4b3cdecf307ccda7416b98399bce79bd8b3a0718f070ae27b3499389d95779"
OUT = ROOT/"work/p03/F04"
LEVELS = (5,10,15)
SPAN = (10,20,40)


def track(name, commands):
    job, arm = name.rsplit("-",1)
    p=JOBS/job/arm
    summary=json.loads((p/"result.json").read_bytes())
    meta=json.loads((p/"w55-f/manifest.json").read_bytes())
    mass=meta["model_mass_kg"]
    require(abs(mass-15.206408)<1.e-8 and summary["code"]=="60f305f6ac67fc4b48385e779f6b97b5cc23cca7", name)
    origin=round(summary["query_start_s"]*5000)
    source=hashlib.sha256()
    files=sorted(p.glob("actuation-*.npz"))
    data=[]
    for f in files:
        source.update(bytes.fromhex(sha(f)))
        with np.load(f) as z:
            require(str(z["fields"])=="time_s,qvel_j12,applied_tau12,grf12,foot_v12", f.name)
            data.append(z["signal"][:,[0,27,30,33,36]])
    raw=np.concatenate(data).astype(float)
    require(len(raw)==summary["query_steps"] and np.max(np.abs(raw[:,0]*5000-origin-np.arange(1,len(raw)+1)))<.1,
            "5 kHz clock discontinuity")
    force=raw[:,1:]
    require(np.isfinite(force).all(), "nonfinite GRF")
    contacts=[json.loads(s) for s in (p/"w55-f/contact-events.jsonl").read_bytes().splitlines() if s]
    lifts=[e for e in contacts if e["kind"]=="liftoff_committed"]
    seen=set()
    metrics=[]
    for command in commands:
        if command["wait"] or "lift_serial" not in command:
            continue
        number=command["lift_serial"]
        require(number not in seen, "two moving actions claimed one swing")
        seen.add(number)
        l=lifts[number]
        issue=command["issue_ms"]*5
        lift=round(l["time_s"]*5000)-origin
        require(lift-issue==command["lift"]*5, "swing alignment")
        first=round(l["fixed_apex_s"]*5000)-origin
        end=min(issue+12000,len(force))
        if number+2<len(lifts):
            end=min(end,round(lifts[number+2]["time_s"]*5000)-origin-1)
        pair=[("FL","FR","RL","RR").index(s) for s in l["legs"]]
        samples=force[first-1:end][:,pair]
        def delay(k):
            return None if k is None else (first+int(k)-issue)/5
        def initial(a):
            z=np.flatnonzero(a)
            return delay(z[0]) if len(z) else None
        row=dict(arm=name, owner=command["mode"], serial=number, issue_ms=command["issue_ms"],
                 followup_ms=command["followup_ms"], pair=pair, release=command["actual_release"],
                 confirmed=command["confirmed_pair"], controller40=command["bearing40"],
                 force_onset_ms=[initial(y>=3.) for y in samples.T])
        for n in LEVELS:
            mask=(samples >= (n/100.)*mass*9.81).all(1)
            for width in SPAN:
                row[f"fz{n}_{width}"]=delay(continuous(mask,1+5*width))
        metrics.append(row)
    return metrics,dict(sha256_chain=source.hexdigest(), physical_samples=len(force), files=len(files),
                        unique_lifts=len(lifts), owned=len(seen), unmatched_lifts=len(lifts)-len(seen))


def summarize(rows):
    keep=[x for x in rows if x["followup_ms"]>=2500]
    out=dict(owners=len(rows), retained=len(keep))
    for field in ["controller40","release","confirmed"]+[f"fz{n}_{ms}" for n in LEVELS for ms in SPAN]:
        v=[r[field] for r in keep if r[field] is not None]
        out[field]=dict(observed=len(v),unobserved=len(keep)-len(v),by350=sum(x<=350 for x in v),
                       median_ms=float(np.median(v)) if v else None)
    common=[x for x in keep if x["fz10_40"] is not None and x["release"] is not None]
    out["release_before_load40"]=sum(x["release"]<x["fz10_40"] for x in common)
    out["both_available"]=len(common)
    out["disagree_350"]=sum(((x["controller40"] or 9999)<=350)!=((x["fz10_40"] or 9999)<=350) for x in keep)
    return out


def main():
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 required")
    require(sha(INDEX)==DIGEST,"W63 owner ledger changed")
    commands=defaultdict(list)
    for row in map(json.loads,INDEX.read_bytes().splitlines()):
        commands[row["track"]].append(row)
    require(len(commands)==64,"manifest changed")
    OUT.mkdir(parents=True,exist_ok=False)
    by_arm=defaultdict(list)
    manifest={}
    with (OUT/"physical.jsonl").open("x") as stream:
        for name,items in sorted(commands.items()):
            rows,source=track(name,items)
            by_arm[name[-2:]].extend(rows)
            for x in rows:
                stream.write(json.dumps(x,allow_nan=False)+"\n")
            manifest[name]=dict(result=summarize(rows),**source)
            print(name,len(rows),flush=True)
    save(OUT/"manifest.json",manifest)
    summary={name:summarize(rows) for name,rows in by_arm.items()}
    require(summary["C0"]["retained"]==2090 and summary["C1"]["retained"]==1252,
            "unexpected owner count")
    total=sum(x["physical_samples"] for x in manifest.values())
    require(total==7595160, "raw clock denominator")
    report=dict(id="P03-dev-F04", arms=summary, source_sha256=DIGEST, tracks=len(manifest),
                physical_samples=total, new_physics_steps=0, original_parent_families=16,
                event_sha256=sha(OUT/"physical.jsonl"),
                scope="5 kHz simulator label. Each foot >= 5/10/15 percent bodyweight for 10/20/40 ms. "
                      "Measure from issue, search from swing apex to next swing of this pair or 2400 ms. "
                      "No scheduling gate or command used to certify force. Conditional on 2.5 s followup. "
                      "Threshold sensitivity, not learned control or measured robot performance.")
    save(OUT/"result.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    main()
