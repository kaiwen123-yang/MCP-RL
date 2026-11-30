"""Evaluate the two untrained control laws on the same eight unchanged historical windows."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import sys
import time

from s1_w59_learner_critic import atomic_json
from w62.learning.campaign import RUN,RESULT
from w62.learning.watch import native


def main():
    registrations=[(m,case) for m in ("Zero-actor","Fixed-B0") for case in ("A","B")]
    def one(item):
        method,case=item
        rows=[]
        for stage in ("short","recovered"):
            for phase in ("U1","U2"):
                status=native(method,6201,0,case,stage,phase)
                rows.append(dict(method=method,case=case,gap=stage,entry=phase,status=status))
        return rows
    with (RUN/"legacy-matched-untrained.lock").open("a") as lock,ThreadPoolExecutor(4) as workers:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        outcomes=[r for group in workers.map(one,registrations) for r in group]
    atomic_json(RESULT/"legacy-untrained-lifecycle.json",dict(closed=outcomes,training_used=0,actual_ended=len(outcomes),
          registered_separately_from_the_120_learned_windows=True,ended_unix=time.time()))


if __name__=="__main__":
    main()

