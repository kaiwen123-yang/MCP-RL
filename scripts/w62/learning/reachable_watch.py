"""Offer frozen W62 actors to the preregistered B0 held-out evaluation using the common physics pool."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import ROOT,STUDY,SPEC
from w62.learning.campaign import head,leased,read
from w62.motion.world import heldout_protocol

SUB=Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning")/STUDY


def main(trained,development):
    basis=trained/"work/w62/learning"/STUDY
    results=trained/SUB
    ready=read(development)
    if not ready["completed_query_window"] or not ready["route_returned"] or not ready["history"]["matches"]:
        raise ValueError("Expected a closed B0 development task with a measured cross-foot match")
    while not (basis/"formal-freeze.json").exists():
        if (results/"admission.json").exists():return
        time.sleep(20)
    freeze=read(basis/"formal-freeze.json")
    if any(file_digest(ROOT/p)!=s for p,s in freeze["X_sources"].items()):
        raise ValueError("Reachable evaluator uses a different common controller")
    b0="scripts/w62/motion/b0.py"
    if file_digest(ROOT/b0)!=freeze["sources"][b0]:
        raise ValueError("Reachable evaluator uses a different B0 source")
    policy_doc=read(ROOT/"experiments/terrain_memory/w62/learning/reachable-evaluation.json")
    rev=subprocess.check_output(["git","rev-parse","--short=12","HEAD"],cwd=ROOT,text=True).strip()
    raw=basis/"reachable-evaluation"/rev
    raw.mkdir(parents=True,exist_ok=True)
    small=results/"reachable-evaluation"/rev
    subsets={}
    for row in policy_doc["instances"]:
        case=row["case"]
        proto,specimen=heldout_protocol(case)
        if specimen!=row["material_specimen_seed"]:
            raise ValueError("Registered material cases are out of sync")
        path=raw/f"{case}-resolved-protocol.json"
        atomic_json(path,proto)
        subsets[case]=path,specimen,row["primary_gap"]
    atomic_json(small/"manifest.json",dict(eval_commit=rev,actor_runtime=freeze["runtime"],source_development=str(development),
        source_development_sha256=file_digest(development),registration=policy_doc,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
    def evaluate(item):
        method,seed,case,version=item
        label=head(method,seed)
        p=small/label/(case+".json")
        if p.exists():return
        policy=basis/label/f"policy-{version:03d}.pt"
        out=raw/label/case
        protocol,specimen,gap=subsets[case]
        command=[sys.executable,"-m","w62.learning.reachable","--checkpoint",str(policy),"--out",str(out),
            "--case",case,"--specimen",str(specimen),"--gap",gap,"--protocol",str(protocol)]
        rc=leased(f"w62-e-history-{label}-{case}",1,command,4.,2.5)
        summary=out/"summary.json"
        data=read(summary) if summary.exists() else dict(reason="technical_interruption",exit_code=rc,attempt=str(out))
        atomic_json(p,dict(**data,raw=str(out),physical_lease_slots=1))
    with (raw/"manager.lock").open("a") as lock,ThreadPoolExecutor(6) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        offered=set(); pending=[]
        while True:
            for method,seed in [("Zero-actor",6201),("Fixed-B0",6201)]+[(m,s) for m in SPEC["training_methods"] for s in SPEC["learning_seeds"]]:
                v=0 if method in ("Zero-actor","Fixed-B0") else 32
                label=head(method,seed)
                if not (basis/label/f"policy-{v:03d}.pt").exists():continue
                if v and not (results/label/"freeze-08192.json").exists():continue
                for case in subsets:
                    item=method,seed,case,v
                    if item not in offered:
                        offered.add(item);pending.append(pool.submit(evaluate,item))
            for job in tuple(pending):
                if job.done():
                    job.result();pending.remove(job)
            if (results/"training-lifecycle.json").exists() and not pending:return
            time.sleep(25)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trained",required=True,type=Path)
    p.add_argument("--development",required=True,type=Path)
    a=p.parse_args()
    main(a.trained,a.development)

