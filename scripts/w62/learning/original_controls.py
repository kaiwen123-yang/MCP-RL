"""Qualify the actual zero actor and fixed B0 on the registered continuous R12 route."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import time

from s1_w59_learner_critic import atomic_json
from w62.learning.campaign import RUN,RESULT
from w62.learning.watch import native


def chain(item):
    method,case=item
    rows=[]
    for stage in ("E30","E60","E300","E600"):
        state=native(method,6201,0,case,stage,"nominal")
        rows.append(dict(stage=stage,status=state))
        if state!="passed":break
    return dict(method=method,case=case,earned_stages=rows)


if __name__=="__main__":
    registrations=[(method,case) for method in ("Zero-actor","Fixed-B0") for case in ("A","B")]
    with (RUN/"original-continuous-v2-controls.lock").open("a") as lock,ThreadPoolExecutor(4) as workers:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        outcomes=list(workers.map(chain,registrations))
    atomic_json(RESULT/"original-continuous-v2-controls.json",dict(evaluator="w62-e-r12-original-continuous-v2",
        chains=outcomes,used=0,ended_unix_s=time.time()))

