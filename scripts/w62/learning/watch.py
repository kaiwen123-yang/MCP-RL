"""Release trained checkpoints to single-lease curves and native evaluations as they freeze."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.campaign import ROOT,RUN,RESULT,SPEC,STUDY,CASES,VERSIONS,head,read,leased,prepare
from w62.learning.final import evaluation_head,ident,LEDGER
from w61.learning.render import render


def curve(method,seed,version,case):
    label=head(method,seed)
    name=f"w62-e-curve-{label}-v{version:03d}-{case}"
    small=RESULT/label/(name+".json")
    if small.exists():
        return
    out=RUN/"curve-originals"/name
    ck=RUN/label/f"policy-{version:03d}.pt"
    cmd=[sys.executable,"-m","w62.learning.collect","--out",str(out),"--weights",str(ck),
         "--method",method,"--case",case,"--seed",str(seed),"--version",str(version),
         "--role","curve","--quota","100000","--duration","60"]
    rc=leased(name,1,cmd,3.,1.)
    record=out/"result.json"
    data=read(record) if record.exists() else {}
    receipt=dict(id=name,method=method,seed=seed,version=version,case=case,rc=rc,raw=str(out),used=0,
                 physical_steps=data.get("physical_steps",0),physical_s=data.get("physical_s"),reason=data.get("terminal_kind","technical_interruption"),
                 task_success=data.get("complete"),progress=data.get("progress"),mechanical_work_J=data.get("absolute_mechanical_work_J"),
                 actor_sha256=file_digest(ck),result_sha256=file_digest(record) if record.exists() else None)
    if receipt["physical_steps"]:
        receipt["video"]=render(out)
    atomic_json(small,receipt)


def native(method,seed,version,case,kind,cond):
    name=ident(method,seed,version,case,kind,cond)
    receipt=LEDGER/evaluation_head(method,seed,kind)/(name+"-physical.json")
    if not receipt.is_file():
        cmd=[sys.executable,"-m","w62.learning.final",method,str(seed),str(version),case,kind,cond]
        size={"E30":2.5,"E60":4.5,"E300":20.,"E600":40.,"short":12.,"recovered":20.}[kind]
        rc=leased(name,1,cmd,5.,size)
        if not receipt.is_file():
            atomic_json(receipt,dict(id=name,used_training_events=0,stage_status="technical_interruption",rc=rc,
                                    raw=str(RUN/"final-originals"/name),physical_samples=0 if not (RUN/"final-originals"/name).exists() else None))
    row=read(receipt)
    # All native renderers are separate OS processes, preventing a shared mutable render root.
    if row.get("physical_samples") and not receipt.with_name(name+"-media.json").exists():
        subprocess.run([sys.executable,"-m","w62.learning.media",str(receipt)],check=True)
    return row["stage_status"]


def native_case(method,seed,v,case):
    for kind in ("E30","E60","E300","E600"):
        if native(method,seed,v,case,kind,"nominal")!="passed":
            break


def registry():
    # Only fork admissible evals; one blocked seed never withholds the other sixteen streams.
    queued=set()
    with (RUN/"evaluator.lock").open("a") as lock,ThreadPoolExecutor(12) as workers:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=[]
        def offer(key,fn,*args):
            if key not in queued:
                jobs.append(workers.submit(fn,*args))
                queued.add(key)
        while True:
            for method in ("Zero-actor","Fixed-B0"):
                seed=SPEC["learning_seeds"][0]
                if not (RUN/head(method,seed)/"policy-000.pt").exists():
                    prepare(method,seed)
                for case in CASES:
                    offer((method,"original",case),native_case,method,seed,0,case)
            for seed in SPEC["learning_seeds"]:
                for method in SPEC["training_methods"]:
                    label=head(method,seed)
                    for node in SPEC["curve_nodes"]:
                        if not (RESULT/label/f"freeze-{node:05d}.json").exists():
                            continue
                        v=node//(SPEC["distinct_used_per_case_per_batch"]*2)
                        for case in CASES:
                            offer((label,"curve",v,case),curve,method,seed,v,case)
                            if v==VERSIONS:
                                offer((label,"original",case),native_case,method,seed,v,case)
                                for kind in ("short","recovered"):
                                    for phase in ("U1","U2"):
                                        offer((label,case,kind,phase),native,method,seed,v,case,kind,phase)
            for job in tuple(jobs):
                if job.done():
                    job.result()
                    jobs.remove(job)
            if (RESULT/"training-lifecycle.json").exists() and not jobs:
                return
            time.sleep(20)


if __name__=="__main__":
    registry()

