"""Freeze fresh actors serially so PyTorch process-global initialization cannot interleave across heads."""
import hashlib
import json
from pathlib import Path

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.campaign import SPEC,RESULT,RUN,prepare,policy_path,load


def main():
    record=[]
    for seed in SPEC["learning_seeds"]:
        for method in SPEC["training_methods"]:
            prepare(method,seed)
            path=policy_path(method,seed,0)
            initial=load(path)
            if initial["used"]!=0 or initial["version"]!=0:
                raise ValueError("Expected newly initialized untrained head")
            record.append(dict(seed=seed,method=method,checkpoint=str(path),checkpoint_sha256=file_digest(path),
                actor_sha256=initial["actor_sha"],critic_sha256=initial["critic_sha"],
                rng={name:hashlib.sha256(state.numpy().tobytes()).hexdigest() for name,state in initial["rng"].items()}))
    groups=[[r for r in record if r["seed"]==s] for s in SPEC["learning_seeds"]]
    for group in groups:
        if len({(r["actor_sha256"],r["critic_sha256"],tuple(r["rng"].items())) for r in group})!=1:
            raise ValueError("Same-seed initial actor, critic or persistent RNG differs among methods")
    if len({g[0]["actor_sha256"] for g in groups})!=len(groups):
        raise ValueError("Learning seeds share identical initial trunks")
    if len({g[0]["rng"][role] for g in groups for role in g[0]["rng"]})!=4*len(groups):
        raise ValueError("Distinct collector and minibatch streams share identical state")
    atomic_json(RESULT/"initial-streams.json",dict(heads=record,matching="Within each learning seed all five untrained actor/critic parameter sets and rollout RNG match byte-for-byte. The three seeds have distinct trunks and 12 independent role states.",
           formal_training_events=0,new_critic_updates=0,new_actor_updates=0,new_physical_steps=0))


if __name__=="__main__":
    main()

