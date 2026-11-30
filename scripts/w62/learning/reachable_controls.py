"""Summarize the two untrained controls on independent B0 histories after all three branches close."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import ROOT,RESULT,STUDY


def read(path):
    return json.loads(path.read_text())


def summarize(training,evaluator):
    raw=ROOT/"work/w62/snapshots"/training/"work/w62/learning"/STUDY/"reachable-evaluation"/evaluator
    rows=[]; groups=[]
    for method in ("fixed-b0","zero-actor"):
        for case in ("A","B"):
            group=raw/f"{method}-s6201"/case
            if not (group/"summary.json").exists():
                return False
            summary=read(group/"summary.json")
            digests={}
            for arm in ("shared","private","reset"):
                d=group/arm
                r=read(d/"result.json")
                h=r["history"];alt=read(d/"policy-history.json")["alternate_gap_readout"]
                with np.load(d/"trajectory.npz") as z:
                    # MotionWorld saves actual controller compute time as the final column.
                    # Independent wall latency is not part of the physical state or command.
                    physical=np.ascontiguousarray(z["control"][:,:-1])
                digests[arm]=hashlib.sha256(physical.tobytes()).hexdigest()
                rows.append(dict(method=method,case=case,specimen=summary["specimen"],arm=arm,primary_gap=h["gap_class"],
                         reason=r["reason"],history_opportunities=h["source_opportunities"],released_pairs=h["released_pairs"],
                         primary_matches=h["matches"],secondary_gap=alt["gap_class"],secondary_matches_same_physics=alt["matches"],
                         query_steps=r["query_steps"],progress_m=r["progress_m"],route_returned=r["route_returned"],
                         home_error_m=r["home_error_m"],actual_work_J=r["absolute_work_J"],peak_fz_N=r["max_vertical_force_N"],
                         action_changes_at_identical_state=summary["arms"][arm]["same_state_action_changes"],
                         raw_result_sha256=file_digest(d/"result.json")))
            groups.append(dict(method=method,case=case,physical_trajectory_sha256=digests,
                complete_observed_physics_identical_across_three_input_arms=len(set(digests.values()))==1,
                support_physical_steps=summary["support_physical_steps"]))
    out=dict(training_runtime=training,evaluator=evaluator,matched_supports=4,actual_queries=len(rows),
        total_query_physics_steps=sum(r["query_steps"] for r in rows),shared_support_steps=sum(g["support_physical_steps"] for g in groups),
        training_used=0,completed_routes=sum(r["route_returned"] for r in rows),primary_mechanism_matches=sum(r["primary_matches"] for r in rows),
        rows=rows,groups=groups,scope="Deterministic controls have no trained history-sensitive actor. Paired physical reproducibility and actual task exposure at independent material/entry instances are measured. The alternative gap is a secondary score on the same physical query.")
    p=RESULT/"runs"/training/"reachable-evaluation"/evaluator/"untrained-matched-controls.json"
    atomic_json(p,out)
    print(out["actual_queries"],out["completed_routes"],out["primary_mechanism_matches"],out["total_query_physics_steps"],
          [g["complete_observed_physics_identical_across_three_input_arms"] for g in groups])
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("training");p.add_argument("evaluator")
    a=p.parse_args()
    raise SystemExit(0 if summarize(a.training,a.evaluator) else 2)

