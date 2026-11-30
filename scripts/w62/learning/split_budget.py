"""Release the atomic training pair before additional physical secants and CPU-only optimization.

The scientific collector, update and ledger writer are imported from the immutable training runtime.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning import campaign as frozen
from w62.learning.policy import ROOT,RUN,RESULT,SPEC


def receipt(method,seed,v):
    return RUN/frozen.head(method,seed)/f"collection-{v:03d}.json"


def collect(method,seed,v):
    groups=json.loads(os.environ["W61_PAIR_CPUS"])
    slots=os.environ["W61_SLOTS"]
    if len(groups)!=2 or len(slots.split(","))!=2:
        raise ValueError("The real A/B streams require an atomic pair allocation")
    with ThreadPoolExecutor(2) as workers:
        streams=list(workers.map(lambda z:frozen.one_case(method,seed,v,*z),zip(frozen.CASES,groups)))
    info=dict(method=method,seed=seed,version=v,slots=slots,groups=groups,
              cases=[dict(episodes=ep,rng=str(rng) if rng else None,closed=len(rows)) for rows,ep,rng in streams],
              closed_unix=time.time())
    atomic_json(receipt(method,seed,v),info)


def measure(method,seed,v):
    collection=frozen.read(receipt(method,seed,v))
    chosen=v%2
    scope=json.loads(os.environ["W61_PAIR_CPUS"]) if method=="E-exec" else [sorted(os.sched_getaffinity(0))]
    if method=="E-exec" and (len(scope)!=1 or len(os.environ["W61_SLOTS"].split(","))!=1):
        raise ValueError("A measured response sequence uses one physical stream")
    ck=frozen.policy_path(method,seed,v)
    first=collection["cases"][chosen]["episodes"][0]["raw"]
    dst=ck.parent/f"geometry-{v:03d}"
    sample=frozen.assemble(dst,method,seed,v,frozen.CASES[chosen],Path(first),ck,scope[0])
    atomic_json(dst/"resource.json",dict(measurement_sha256=file_digest(dst/"measurement.json"),
             slots=(os.environ.get("W61_SLOTS") if method=="E-exec" else None),real_physics_steps=sample["total_extra_physics_steps"],
             frozen_collection_pair=collection["slots"],observation="paired collectors already released"))


def finalize(method,seed,v):
    r=frozen.read(receipt(method,seed,v))
    # Preserve the original collector identity in the original writer. No physical caller is reachable here.
    os.environ["W61_SLOTS"]=r["slots"]
    os.environ["W61_PAIR_CPUS"]=json.dumps(r["groups"])
    def saved(m,s,ver,case,cpus):
        ep=r["cases"][frozen.CASES.index(case)]
        rows=[]
        for e in ep["episodes"]:
            path=Path(e["raw"])/"events.jsonl"
            if path.exists():
                rows.extend(json.loads(x) for x in path.read_text().splitlines())
        if len(rows)!=ep["closed"]:
            raise ValueError("Closed on-policy ledger changed")
        return rows,ep["episodes"],Path(ep["rng"]) if ep["rng"] else None
    frozen.one_case=saved
    frozen.assemble=lambda folder,*args: frozen.read(folder/"measurement.json")
    return frozen.paired(method,seed,v)


def run_head(item):
    method,seed=item
    label=frozen.head(method,seed)
    frozen.prepare(method,seed)
    for v in range(frozen.VERSIONS):
        result=RESULT/label/f"train-{v:03d}.json"
        ck=frozen.policy_path(method,seed,v)
        args=[method,str(seed),str(v)]
        if not result.exists():
            if not receipt(method,seed,v).exists():
                name=f"w62-e-streams-{label}-v{v:03d}"
                rc=frozen.leased(name,2,[sys.executable,str(Path(__file__).resolve()),"collect",*args],5.5,9.)
                if rc or not receipt(method,seed,v).exists():
                    return dict(head=label,status="technical_collection",version=v,rc=rc)
            data=frozen.read(receipt(method,seed,v))
            if all(c["closed"]==frozen.BATCH and c["rng"] for c in data["cases"]) and method in ("E-nominal","E-exec"):
                if not (ck.parent/f"geometry-{v:03d}"/"measurement.json").is_file():
                    if method=="E-exec":
                        name=f"w62-e-response-{label}-v{v:03d}"
                        rc=frozen.leased(name,1,[sys.executable,str(Path(__file__).resolve()),"measure",*args],3.,2.)
                        if rc:
                            return dict(head=label,status="technical_response",version=v,rc=rc)
                    else:
                        measure(method,seed,v)
            # Bound head optimizers to one active CPU trainer; actual physics lease count here is zero.
            import subprocess
            with (RUN/"cpu-optimizer.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                rc=subprocess.run([sys.executable,str(Path(__file__).resolve()),"finalize",*args]).returncode
            if not result.exists():
                return dict(head=label,status="technical_update",version=v,rc=rc)
        row=frozen.read(result)
        if row["status"]!="updated":
            return dict(head=label,status=row["status"],version=v,used=row["cumulative_used"])
        if row["cumulative_used"] in SPEC["curve_nodes"]:
            atomic_json(RESULT/label/f"freeze-{row['cumulative_used']:05d}.json",
                        {k:row[k] for k in ("seed","method","checkpoint","cumulative_used","new_checkpoint_sha256")})
    return dict(head=label,status="frozen",used=SPEC["training_events_per_head"])


def run():
    if not (RUN/"formal-freeze.json").is_file():
        raise ValueError("Missing actual W62 qualification")
    for seed in SPEC["learning_seeds"]:
        for method in SPEC["training_methods"]:
            frozen.prepare(method,seed)
    items=[(m,s) for s in SPEC["learning_seeds"] for m in SPEC["training_methods"]]
    with (RUN/"manager.lock").open("a") as lock, ThreadPoolExecutor(len(items)) as workers:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        heads=list(workers.map(run_head,items))
    atomic_json(RESULT/"training-lifecycle.json",dict(heads=heads,closed_unix=time.time(),**frozen.BACKGROUND))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["run","collect","measure","finalize"])
    p.add_argument("parameters",nargs="*")
    a=p.parse_args()
    if a.mode=="run":
        run()
    else:
        m,s,v=a.parameters
        {"collect":collect,"measure":measure,"finalize":finalize}[a.mode](m,int(s),int(v))

