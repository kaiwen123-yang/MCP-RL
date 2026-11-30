"""Summarize all fifteen completed first W62 updates and quantify independently acquired common trajectories."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import ROOT,RESULT,STUDY,SPEC


def read(path):
    return json.loads(path.read_text())


def run(rev):
    src=ROOT/"work/w62/snapshots"/rev
    small=src/RESULT.relative_to(ROOT)
    raw=src/"work/w62/learning"/STUDY
    trials=[]
    pairs=defaultdict(dict)
    for seed in SPEC["learning_seeds"]:
        for method in SPEC["training_methods"]:
            name=method.lower()+"-s"+str(seed)
            p=small/name/"train-000.json"
            r=read(p); a=r["algorithm"]
            item=dict(method=method,seed=seed,requested=r["requested"],closed=r["closed"],used=r["new_used"],
                      excluded=r["excluded"],physics_steps=r["new_physical_steps"],physics_s=r["new_training_simulation_s"],
                      response_steps=r["new_response_physical_steps"],actor_steps=a["accepted_actor_steps"],critic_steps=a["critic_updates"],
                      status=r["status"],KL=a["kl"],paired_collector_slots=r["slots"],update_receipt_sha256=file_digest(p),
                      checkpoint_sha256=r["new_checkpoint_sha256"])
            response=raw/name/"geometry-000"/"measurement.json"
            if response.exists():
                m=read(response)
                item["response"]=dict(event_id=m["event_id"],source=m["kind"],prefix_steps=m["prefix_physics_substeps"],
                    future_steps=m["response_physics_substeps"],sha256=file_digest(response))
            trials.append(item)
            for case in SPEC["scenarios"]:
                episodes=r["episodes"][case]
                pairs[seed,case][method]=[dict(physical_s=e["physical_s"],closed=e["observed"],
                    trajectory_npz_sha256=file_digest(Path(e["raw"])/"trajectory.npz")) for e in episodes]
    pair_summary=[]
    for (seed,case),methods in pairs.items():
        reference=methods["PPO"]
        pair_summary.append(dict(seed=seed,case=case,all_five_complete_trajectory_digests_match=all(rows==reference for rows in methods.values()),
                                 independently_acquired_heads=list(methods),per_head_real_episodes=reference))
    summary=dict(scope="First 256 real transitions of every head. These are optimizer mechanism observations before any 2048-event curve node or final 8192 checkpoint.",
        independent_trajectory_match=pair_summary,trials=trials,
        totals={k:sum(t[k] for t in trials) for k in ("requested","closed","used","excluded","physics_steps","physics_s","response_steps","actor_steps","critic_steps")},
        updates=len(trials),imagined_used=0,used_per_head=256)
    p=RESULT/"runs"/rev/"first-real-update-matrix.json"
    atomic_json(p,summary)
    print(summary["totals"],[(v["seed"],v["case"],v["all_five_complete_trajectory_digests_match"]) for v in pair_summary])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("revision")
    run(p.parse_args().revision)

