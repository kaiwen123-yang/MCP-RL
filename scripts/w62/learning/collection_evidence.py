"""Summarize physical mode exposure and actual guidance at a closed on-policy A/B batch."""
import argparse
from pathlib import Path
import json

import numpy as np
from s1_w59_learner_critic import atomic_json,file_digest
from w62.motion.b0 import resolved_offset,action_map
from w62.learning.policy import ROOT,RESULT,STUDY


def summarize(revision,head,version):
    run=ROOT/"work/w62/snapshots"/revision/"work/w62/learning"/STUDY
    cpath=run/head/f"collection-{version:03d}.json"
    c=json.loads(cpath.read_text())
    cases=[]
    for case,stream in zip(("A","B"),c["cases"]):
        modes=np.zeros(3,dtype=np.int64)
        forecast_opportunity=0
        guided=[]
        steps=0
        consumed=0.
        raw_refs=[]
        for ep in stream["episodes"]:
            directory=Path(ep["raw"])
            raw_refs.append(dict(raw=str(directory),result_sha256=file_digest(directory/"result.json"),
                events_sha256=file_digest(directory/"events.jsonl"),swings_sha256=file_digest(directory/"swing.json")))
            steps+=ep["physical_steps"]
            consumed+=ep["wall_s"]
            rows=[json.loads(a) for a in (directory/"events.jsonl").read_text().splitlines()]
            swings=json.loads((directory/"swing.json").read_text())
            modes+=np.bincount([r["mode"] for r in rows],minlength=3)
            for r in rows:
                ctx=r["response_context"]
                forecast_opportunity+=any(resolved_offset(leg,np.array(ctx["nominal_landing"][leg]),
                    np.array(ctx["rotation"]),2,action_map(2,np.zeros(4)),ctx["target"])[2]
                    for leg in ctx["pair"] if ctx["nominal_landing"][leg] is not None)
            guided += swings
        cases.append(dict(case=case,episodes=len(stream["episodes"]),closed=stream["closed"],physics_steps=steps,
            mode_counts=modes.tolist(),transport_wall_s=consumed,forecast_events_where_mode2_could_guide=forecast_opportunity,
            actual_swings=len(guided),actual_target_guided_swings=sum(bool(s["guided"]) for s in guided),
            actual_nonzero_swing_changes=sum(np.linalg.norm(s["delta_m"])>1.e-8 for s in guided).item(),raw=raw_refs))
    out=RESULT/"runs"/revision/"physical-events"/head/f"batch-{version:03d}.json"
    atomic_json(out,dict(head=head,version=version,paired_slots=c["slots"],collection_source_sha256=file_digest(cpath),cases=cases,
             note="Three mode counts refer to closed policy events. Actual guided swings and forecast target reachability are different clocks. The matched learner update receipt alone establishes used training events."))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("revision");p.add_argument("head");p.add_argument("version",type=int)
    a=p.parse_args()
    out=summarize(a.revision,a.head,a.version)
    for row in json.loads(out.read_text())["cases"]:
        print(row["case"],row["closed"],row["mode_counts"],row["forecast_events_where_mode2_could_guide"],row["actual_target_guided_swings"])

