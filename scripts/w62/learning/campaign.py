"""Fresh on-policy W62 heads. A single shared-pool lease covers each A/B pair."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from s1_w59_learner_critic import atomic_json, atomic_weights, file_digest
from w61.learning.hybrid import weight_digest
from w62.learning.actions import active_fields,mode_prior
from w62.learning.policy import CONFIG,ROOT,RUN,RESULT,SPEC,STUDY,heads,rng
from w62.learning.response import assemble
from w62.learning.update import OPT,update

POOL = Path("/root/autodl-tmp/MCP-RL-w62/scripts/w61/lease.py")
CASES = SPEC["scenarios"]
BATCH = SPEC["distinct_used_per_case_per_batch"]
VERSIONS = SPEC["training_events_per_head"]//(len(CASES)*BATCH)
BACKGROUND = dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)


def read(path):
    return json.loads(path.read_text())


def head(method,seed):
    return f"{method.lower()}-s{seed}"


def policy_path(method,seed,version):
    return RUN/head(method,seed)/f"policy-{version:03d}.pt"


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def prepare(method,seed):
    checkpoint = policy_path(method,seed,0)
    if checkpoint.exists():
        return
    actor,critic=heads(seed,active_fields(),mode_prior())
    optimizers=[torch.optim.Adam(net.parameters(),lr=OPT["lr"]) for net in (actor,critic)]
    ck=dict(study=STUDY,method=method,seed=seed,version=0,used=0,
        actor=actor.state_dict(),critic=critic.state_dict(),actor_sha=weight_digest(actor),critic_sha=weight_digest(critic),
        actor_optimizer=optimizers[0].state_dict(),critic_optimizer=optimizers[1].state_dict(),
        rng={k:rng(seed,k).get_state() for k in ("explore-A","explore-B","actor","critic")})
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    atomic_weights(checkpoint,ck)
    atomic_json(RESULT/head(method,seed)/"initial.json",dict(study=STUDY,seed=seed,method=method,checkpoint=str(checkpoint),
              checkpoint_sha256=file_digest(checkpoint),actor_sha=ck["actor_sha"],critic_sha=ck["critic_sha"],used=0))


def one_case(method,seed,version,case,cpus):
    ck=policy_path(method,seed,version)
    parent=ck.parent/f"train-{version:03d}-{case}"
    parent.mkdir(exist_ok=True)
    events,episodes,stat=[],[],None
    while len(events)<BATCH:
        ep=len(episodes)
        out=parent/f"{STUDY}-{head(method,seed)}-v{version:03d}-{case}-ep{ep:03d}"
        record=out/"result.json"
        if not out.exists():
            command=["taskset","-c",",".join(map(str,cpus)),sys.executable,"-m","w62.learning.collect",
                     "--out",str(out),"--method",method,"--weights",str(ck),"--seed",str(seed),"--version",str(version),
                     "--episode",str(ep),"--case",case,"--role","train","--offset",str(len(events)),
                     "--quota",str(BATCH-len(events)),"--duration",str(SPEC["training_window_s"])]
            if stat is not None:
                command+=["--rng-start",str(stat)]
            with (parent/(out.name+".log")).open("a") as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=False)
        if not record.is_file():
            episodes.append(dict(raw=str(out),reason="incomplete_trajectory"))
            return events,episodes,None
        r=read(record)
        rows=out/"events.jsonl"
        observed=[json.loads(x) for x in rows.read_text().splitlines()] if rows.exists() else []
        events.extend(observed)
        fields=("requested","observed","open_cut","physical_steps","physical_s","reason","terminal_kind","progress",
                "absolute_mechanical_work_J","cpu_h","max_rss_gib","wall_s")
        episodes.append(dict(raw=str(out),**{k:r[k] for k in fields}))
        if r["reason"]=="technical" or not observed:
            episodes[-1]["error"]=r.get("error")
            return events,episodes,None
        stat=out/"rng-end.pt"
    return events,episodes,stat


def paired(method,seed,version):
    folder=RESULT/head(method,seed)
    receipt=folder/f"train-{version:03d}.json"
    if receipt.is_file():
        return read(receipt)["status"]
    if not (RUN/"formal-freeze.json").is_file():
        raise ValueError("The common X/B0 physical identity has not been frozen")
    groups=json.loads(os.environ["W61_PAIR_CPUS"])
    if len(groups)!=2 or len(os.environ["W61_SLOTS"].split(","))!=2:
        raise ValueError("A/B collectors require one two-slot lease")
    checkpoint=policy_path(method,seed,version)
    ck=load(checkpoint)
    with ThreadPoolExecutor(2) as pool:
        outcomes=list(pool.map(lambda cg:one_case(method,seed,version,*cg),zip(CASES,groups)))
    streams, episodes, rng_ends=zip(*outcomes)
    all_ep=[ep for case in episodes for ep in case]
    events=[e for stream in streams for e in stream]
    rec=dict(study=STUDY,method=method,seed=seed,version=version,checkpoint_sha256=file_digest(checkpoint),
        slots=os.environ["W61_SLOTS"],cpu_groups=groups,episodes=dict(zip(CASES,episodes)),planned=2*BATCH,
        requested=sum(e.get("requested",0) for e in all_ep),observed=sum(e.get("observed",0) for e in all_ep),
        closed=len(events),new_used=0,cumulative_used=ck["used"],new_physical_steps=sum(e.get("physical_steps",0) for e in all_ep),
        new_training_simulation_s=sum(e.get("physical_s",0.) for e in all_ep),new_response_physical_steps=0,**BACKGROUND)
    if None in rng_ends or any(len(s)!=BATCH for s in streams):
        rec.update(status="collection_incomplete",excluded=rec["requested"])
        atomic_json(receipt,rec)
        return rec["status"]
    for case,rows in zip(CASES,streams):
        if any((r["version"],r["seed"],r["method"],r["case"],r["actor_sha"],r["position"])!=
                (version,seed,method,case,ck["actor_sha"],i) for i,r in enumerate(rows)):
            raise ValueError("Ledger identity does not match this frozen actor")
    sample=None
    if method in ("E-exec","E-nominal"):
        ci=version%2
        sample=assemble(checkpoint.parent/f"geometry-{version:03d}",method,seed,version,CASES[ci],
                        Path(episodes[ci][0]["raw"]),checkpoint,groups[ci])
        rec.update(response=sample["status"],response_receipt=str(checkpoint.parent/f"geometry-{version:03d}"/"measurement.json"),
                   new_response_physical_steps=sample["total_extra_physics_steps"])
        if sample["status"]!="complete":
            rec.update(status="unmeasured_response",excluded=rec["requested"])
            atomic_json(receipt,rec)
            return rec["status"]
    actor,critic=heads(seed,active_fields(),mode_prior())
    actor.load_state_dict(ck["actor"])
    critic.load_state_dict(ck["critic"])
    optimizers=[torch.optim.Adam(m.parameters(),lr=OPT["lr"]) for m in (actor,critic)]
    for opt,field in zip(optimizers,("actor_optimizer","critic_optimizer")):
        opt.load_state_dict(ck[field])
    ar,cr=(rng(seed,k,ck["rng"][k]) for k in ("actor","critic"))
    info=update(actor,critic,*optimizers,streams,method,ar,cr,sample)
    ids=[r["event_id"] for r in events]
    # Event identifiers include the checkpoint version, head, case, episode and event index.
    atomic_json(checkpoint.parent/f"used-{version:03d}.json",dict(event_ids=ids))
    out=policy_path(method,seed,version+1)
    streams_out={"explore-"+case:load(stat) for case,stat in zip(CASES,rng_ends)}
    streams_out.update(actor=ar.get_state(),critic=cr.get_state())
    atomic_weights(out,dict(study=STUDY,seed=seed,method=method,version=version+1,used=ck["used"]+len(ids),
          actor=actor.state_dict(),critic=critic.state_dict(),actor_sha=weight_digest(actor),critic_sha=weight_digest(critic),
          actor_optimizer=optimizers[0].state_dict(),critic_optimizer=optimizers[1].state_dict(),rng=streams_out))
    rec.update(status="updated",new_used=len(ids),cumulative_used=ck["used"]+len(ids),excluded=rec["requested"]-len(ids),
        algorithm=info,checkpoint=str(out),new_checkpoint_sha256=file_digest(out),
        distinct_event_digest=hashlib.sha256("\n".join(ids).encode()).hexdigest())
    atomic_json(receipt,rec)
    return rec["status"]


def leased(name,slots,command,ram,scratch):
    revision=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","--short=12","HEAD"],text=True).strip()
    name=name+"-"+revision
    jobs=RUN/"leases"
    jobs.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,str(POOL),"--runtime",str(ROOT),"--job",name,"--slots",str(slots),"--cores",str(slots),
          "--ram-gib",str(ram),"--gpu-mib",str(700*slots),"--scratch-gib",str(scratch),"--",*command]
    with (jobs/(name+".log")).open("a") as out:
        return subprocess.run(args,stdout=out,stderr=subprocess.STDOUT).returncode


def head_loop(item):
    method,seed=item
    label=head(method,seed)
    prepare(method,seed)
    for v in range(VERSIONS):
        r=RESULT/label/f"train-{v:03d}.json"
        if not r.exists():
            cmd=[sys.executable,"-m","w62.learning.campaign","pair",method,str(seed),str(v)]
            rc=leased(f"w62-e-{STUDY}-{label}-v{v:03d}",2,cmd,5.5,9.)
            if rc or not r.exists():
                return dict(head=label,status="technical",version=v,returncode=rc)
        result=read(r)
        if result["status"]!="updated":
            return dict(head=label,status=result["status"],version=v,used=result["cumulative_used"])
        if result["cumulative_used"] in SPEC["curve_nodes"]:
            atomic_json(RESULT/label/f"freeze-{result['cumulative_used']:05d}.json",
                        {k:result[k] for k in ("seed","method","checkpoint","cumulative_used","new_checkpoint_sha256")})
    return dict(head=label,status="frozen",used=SPEC["training_events_per_head"])


def run():
    if not (RUN/"formal-freeze.json").is_file():
        raise ValueError("The common X/B0 physical identity has not been frozen")
    for seed in SPEC["learning_seeds"]:
        for method in SPEC["training_methods"]:
            prepare(method,seed)
    items=[(m,s) for s in SPEC["learning_seeds"] for m in SPEC["training_methods"]]
    with (RUN/"manager.lock").open("a") as lock, ThreadPoolExecutor(len(items)) as workers:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        terminal=list(workers.map(head_loop,items))
    atomic_json(RESULT/"training-lifecycle.json",dict(heads=terminal,closed_unix=time.time(),**BACKGROUND))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("pair")
    a.add_argument("method",choices=SPEC["training_methods"])
    a.add_argument("seed",type=int,choices=SPEC["learning_seeds"])
    a.add_argument("version",type=int)
    sub.add_parser("run")
    args=p.parse_args()
    if args.action=="pair":
        raise SystemExit(0 if paired(args.method,args.seed,args.version)=="updated" else 1)
    run()

