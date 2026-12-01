"""Four cold reference policies on the very same held-out frozen-curve physics as earned checkpoints."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import sys
import time

from s1_w59_learner_critic import atomic_json,file_digest
from w61.learning.render import render
from w62.learning.campaign import RUN,RESULT,head,leased,read


def evaluate(item):
    method,case=item;label=head(method,6201);name=f"w62-e-curve-{label}-v000-{case}"
    small=RESULT/label/(name+".json")
    if small.is_file():return read(small)
    folder=RUN/"curve-originals"/name;weights=RUN/label/"policy-000.pt"
    command=[sys.executable,"-m","w62.learning.collect","--out",str(folder),"--weights",str(weights),
             "--method",method,"--case",case,"--seed","6201","--version","0","--role","curve","--quota","100000","--duration","60"]
    if method=="Fixed-B0":command.extend(["--variant","fixed"])
    rc=leased(name,1,command,3.,1.)
    outcome=folder/"result.json";data=read(outcome) if outcome.is_file() else {}
    receipt=dict(id=name,method=method,seed=6201,version=0,case=case,rc=rc,raw=str(folder),used=0,
        reference_protocol="w62-e-curve-matched-untrained-v1",physical_steps=data.get("physical_steps",0),
        physical_s=data.get("physical_s"),reason=data.get("terminal_kind","technical_interruption"),task_success=data.get("complete"),
        progress=data.get("progress"),mechanical_work_J=data.get("absolute_mechanical_work_J"),
        actor_sha256=file_digest(weights),result_sha256=file_digest(outcome) if outcome.exists() else None)
    if receipt["physical_steps"]:receipt["video"]=render(folder)
    atomic_json(small,receipt)
    return receipt


if __name__=="__main__":
    with (RUN/"curve-untrained-comparator.lock").open("a") as lock,ThreadPoolExecutor(4) as workers:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results=list(workers.map(evaluate,[(m,c) for m in ("Zero-actor","Fixed-B0") for c in ("A","B")]))
    atomic_json(RESULT/"curve-untrained-reference-lifecycle.json",dict(actual=results,registered=4,formal_training_used=0,ended_unix_s=time.time()))

